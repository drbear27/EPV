"""Score entity spans and links, then assemble directed triplet candidates."""
from dataclasses import dataclass
from collections import defaultdict
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel
from transformers.utils import ModelOutput


def span_overlap_coefficient(span_a, span_b):
    start = max(int(span_a[0]), int(span_b[0]))
    end = min(int(span_a[1]), int(span_b[1]))
    intersection = max(0, end - start + 1)
    shorter = min(int(span_a[1]) - int(span_a[0]) + 1, int(span_b[1]) - int(span_b[0]) + 1)
    return intersection / max(shorter, 1)


def candidate_spans_compete(head_a, tail_a, head_b, tail_b, threshold):
    return (
        span_overlap_coefficient(head_a, head_b) >= threshold
        and span_overlap_coefficient(tail_a, tail_b) >= threshold
    )


@dataclass
class GridRelationOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    rerank_candidate_tokens: Optional[torch.LongTensor] = None
    rerank_candidate_mask: Optional[torch.BoolTensor] = None
    rerank_candidate_labels: Optional[torch.BoolTensor] = None
    rerank_candidate_scores: Optional[torch.FloatTensor] = None


class BiaffineScorer(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.U = nn.Parameter(torch.empty(hidden_size, 1, hidden_size))
        self.W_x = nn.Linear(hidden_size, 1, bias=False)
        self.W_y = nn.Linear(hidden_size, 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(1))
        nn.init.xavier_uniform_(self.U)
        nn.init.xavier_uniform_(self.W_x.weight)
        nn.init.xavier_uniform_(self.W_y.weight)

    def forward(self, x, y):
        diagonal_weight = torch.diagonal(self.U.squeeze(1))
        bilinear = torch.matmul(x * diagonal_weight, y.transpose(1, 2))
        linear_x = self.W_x(x).squeeze(-1).unsqueeze(2)
        linear_y = self.W_y(y).squeeze(-1).unsqueeze(1)
        return bilinear + linear_x + linear_y + self.bias


class BoundaryConditioner(nn.Module):
    def __init__(self, hidden_size, dropout):
        super().__init__()
        self.projection = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
        )
        nn.init.xavier_uniform_(self.projection[-1].weight)
        nn.init.zeros_(self.projection[-1].bias)

    def forward(self, token_hidden, anchor_hidden):
        expanded_anchor = anchor_hidden.unsqueeze(1).expand_as(token_hidden)
        return self.projection(torch.cat((token_hidden, expanded_anchor), dim=-1))


class RelationConditionedSoftStream(nn.Module):
    """Predict a relation-specific evidence weight for each context word.

    The separator runs after normal joint Query+Context encoding.  It therefore
    cannot create holes inside BERT's contextualisation.  Query and special
    tokens remain unchanged; context tokens retain at least ``residual_floor``.
    """

    def __init__(self, hidden_size, dropout):
        super().__init__()
        self.token_projection = nn.Linear(hidden_size, hidden_size)
        self.relation_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.gate_projection = nn.Linear(hidden_size, 1)
        nn.init.xavier_uniform_(self.token_projection.weight)
        nn.init.zeros_(self.token_projection.bias)
        nn.init.xavier_uniform_(self.relation_projection.weight)
        nn.init.xavier_uniform_(self.gate_projection.weight)
        nn.init.zeros_(self.gate_projection.bias)

    def forward(self, sequence_output, relation_hidden, context_mask, word_ids, residual_floor):
        valid = context_mask.bool() & word_ids.ge(0)
        safe_word_ids = word_ids.clamp_min(0)
        scatter_index = safe_word_ids.unsqueeze(-1).expand_as(sequence_output)
        word_sums = torch.zeros_like(sequence_output).scatter_add(
            1, scatter_index, sequence_output * valid.unsqueeze(-1)
        )
        word_counts = sequence_output.new_zeros(word_ids.shape).scatter_add(
            1, safe_word_ids, valid.to(sequence_output.dtype)
        )
        word_hidden = word_sums / word_counts.clamp_min(1.0).unsqueeze(-1)
        word_valid = word_counts.gt(0)
        interaction = torch.tanh(
            self.token_projection(word_hidden) + self.relation_projection(relation_hidden).unsqueeze(1)
        )
        word_logits = self.gate_projection(self.dropout(interaction)).squeeze(-1)
        word_logits = word_logits.masked_fill(~word_valid, 0.0)
        token_logits = word_logits.gather(1, safe_word_ids).masked_fill(~valid, 0.0)
        token_gate = torch.sigmoid(token_logits).masked_fill(~valid, 0.0)
        floor = min(max(float(residual_floor), 0.0), 1.0)
        context_keep = floor + (1.0 - floor) * token_gate
        keep = torch.where(valid, context_keep, torch.ones_like(context_keep))
        target_hidden = sequence_output * keep.unsqueeze(-1)
        return (target_hidden, token_gate, token_logits, valid)


class RelationExtractorGrid(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.encoder = AutoModel.from_pretrained(args.encoder_name)
        hidden_size = self.encoder.config.hidden_size
        self.rel_bif = BiaffineScorer(hidden_size)
        self.rel_tail_bif = BiaffineScorer(hidden_size)
        self.head_span_bif = BiaffineScorer(hidden_size)
        self.tail_span_bif = BiaffineScorer(hidden_size)
        self.grid_head_start_conditioner = BoundaryConditioner(hidden_size, args.dropout)
        self.grid_tail_start_conditioner = BoundaryConditioner(hidden_size, args.dropout)
        self.grid_head_end_conditioner = BoundaryConditioner(hidden_size, args.dropout)
        self.grid_tail_end_conditioner = BoundaryConditioner(hidden_size, args.dropout)
        self.marker_relation_fusion = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(args.dropout),
            nn.Linear(hidden_size, hidden_size),
        )
        nn.init.normal_(self.marker_relation_fusion[-1].weight, mean=0.0, std=0.001)
        nn.init.zeros_(self.marker_relation_fusion[-1].bias)
        self.target_stream = None
        stream_class = RelationConditionedSoftStream
        self.target_stream = stream_class(hidden_size, args.dropout)
        self.target_stream_boundary_strength = nn.Parameter(
            torch.tensor(float(args.target_stream_boundary_gate_strength))
        )
        self.target_stream_grid_strength = nn.Parameter(
            torch.tensor(float(args.target_stream_grid_gate_strength))
        )
        self.boundary_marker_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.boundary_token_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.eye_(self.boundary_marker_proj.weight)
        nn.init.eye_(self.boundary_token_proj.weight)
        # Keep frozen head initialization for checkpoint and random-stream parity.
        null_feature_size = 16
        null_hidden_size = int(args.null_hidden_size)
        self.null_head = nn.Sequential(
            nn.LayerNorm(null_feature_size),
            nn.Linear(null_feature_size, null_hidden_size),
            nn.GELU(),
            nn.Dropout(float(args.null_dropout)),
            nn.Linear(null_hidden_size, 1),
        )
        verifier_hidden_size = int(args.verifier_hidden_size)
        self.verifier_span_encoder = nn.Sequential(
            nn.LayerNorm(hidden_size * 3), nn.Linear(hidden_size * 3, hidden_size), nn.GELU()
        )
        verifier_feature_size = hidden_size * 5 + 7
        self.candidate_verifier = nn.Sequential(
            nn.LayerNorm(verifier_feature_size),
            nn.Linear(verifier_feature_size, verifier_hidden_size),
            nn.GELU(),
            nn.Dropout(float(args.verifier_dropout)),
            nn.Linear(verifier_hidden_size, 1),
        )

    @staticmethod
    def _marker_hidden(sequence_output, input_ids, token_id):
        marker_mask = input_ids.eq(int(token_id))
        if not marker_mask.any(dim=1).all():
            raise ValueError(f"Candidate marker token id={token_id} is missing")
        positions = marker_mask.float().argmax(dim=1)
        batch_index = torch.arange(input_ids.size(0), device=input_ids.device)
        return sequence_output[batch_index, positions]

    def _condition_marker_with_relation(self, marker_hidden, relation_hidden):
        delta = self.marker_relation_fusion(torch.cat([marker_hidden, relation_hidden], dim=-1))
        return marker_hidden + delta

    def _boundary_similarity(self, sequence_output, word_ids, word_start_mask, anchor_hidden):
        marker = self.boundary_marker_proj(anchor_hidden)
        temperature = max(float(self.args.boundary_temperature), 0.0001)
        valid = word_ids.ge(0)
        safe_word_ids = word_ids.clamp_min(0)
        scatter_index = safe_word_ids.unsqueeze(-1).expand_as(sequence_output)
        word_sums = torch.zeros_like(sequence_output).scatter_add(
            1, scatter_index, sequence_output * valid.unsqueeze(-1)
        )
        word_counts = sequence_output.new_zeros(word_ids.shape).scatter_add(
            1, safe_word_ids, valid.to(sequence_output.dtype)
        )
        word_hidden = word_sums / word_counts.clamp_min(1.0).unsqueeze(-1)
        word_hidden = self.boundary_token_proj(word_hidden)
        word_logits = F.cosine_similarity(marker.unsqueeze(1), word_hidden, dim=-1) / temperature
        token_logits = word_logits.gather(1, safe_word_ids)
        return token_logits.masked_fill(~valid, -10000.0)

    def _entity_span_mask(self, context_mask, word_start_mask, word_end_mask, word_ids):
        start_valid = context_mask.bool() & word_start_mask.bool()
        end_valid = context_mask.bool() & word_end_mask.bool()
        start_words = word_ids.unsqueeze(2)
        end_words = word_ids.unsqueeze(1)
        word_length = end_words - start_words + 1
        max_span = max(int(self.args.max_entity_span), 1)
        return (
            start_valid.unsqueeze(2) & end_valid.unsqueeze(1) & word_length.ge(1) & word_length.le(max_span)
        )

    def _topk_entity_spans(self, logits, valid_span_mask):
        (batch_size, sequence_length, _) = logits.shape
        base_k = max(int(self.args.entity_span_top_k), 1)
        max_candidates = max(int(self.args.entity_span_max_candidates), base_k)
        margin = max(float(self.args.entity_span_margin), 0.0)
        take_k = min(max_candidates, sequence_length * sequence_length)
        masked = logits.detach().float().masked_fill(~valid_span_mask, -10000.0)
        (values, flat_indices) = torch.topk(masked.flatten(1), k=take_k, dim=1)
        cutoff_index = min(base_k, take_k) - 1
        cutoff = values[:, cutoff_index : cutoff_index + 1]
        ranks = torch.arange(take_k, device=logits.device).unsqueeze(0)
        span_mask = values.gt(-1000.0) & (ranks.lt(base_k) | values.ge(cutoff - margin))
        spans = torch.stack([flat_indices // sequence_length, flat_indices % sequence_length], dim=-1)
        spans = spans.masked_fill(~span_mask.unsqueeze(-1), 0)
        return (spans, span_mask, values)

    def _topk_relation_links(self, logits, valid_link_mask):
        (batch_size, sequence_length, _) = logits.shape
        base_k = max(int(self.args.closed_loop_link_top_k), 1)
        max_candidates = max(int(self.args.closed_loop_link_max_candidates), base_k)
        margin = max(float(self.args.closed_loop_link_margin), 0.0)
        take_k = min(max_candidates, sequence_length * sequence_length)
        masked = logits.detach().float().masked_fill(~valid_link_mask, -10000.0)
        (values, flat_indices) = torch.topk(masked.flatten(1), k=take_k, dim=1)
        cutoff_index = min(base_k, take_k) - 1
        cutoff = values[:, cutoff_index : cutoff_index + 1]
        ranks = torch.arange(take_k, device=logits.device).unsqueeze(0)
        link_mask = values.gt(-1000.0) & (ranks.lt(base_k) | values.ge(cutoff - margin))
        links = torch.stack([flat_indices // sequence_length, flat_indices % sequence_length], dim=-1)
        links = links.masked_fill(~link_mask.unsqueeze(-1), 0)
        return (links, link_mask, values)

    @staticmethod
    def _span_pair_masks(head_spans, head_span_mask, tail_spans, tail_span_mask, sequence_length):
        def boundary_mask(spans, valid, side):
            output = torch.zeros(spans.size(0), sequence_length, dtype=torch.long, device=spans.device)
            output.scatter_add_(1, spans[..., side], valid.long())
            return output.gt(0)

        head_start = boundary_mask(head_spans, head_span_mask, 0)
        head_end = boundary_mask(head_spans, head_span_mask, 1)
        tail_start = boundary_mask(tail_spans, tail_span_mask, 0)
        tail_end = boundary_mask(tail_spans, tail_span_mask, 1)
        start_pair_mask = head_start.unsqueeze(2) & tail_start.unsqueeze(1)
        end_pair_mask = head_end.unsqueeze(2) & tail_end.unsqueeze(1)
        return (start_pair_mask, end_pair_mask)

    @staticmethod
    def _binary_token_loss(logits, labels, valid_mask, negative_weight):
        valid = valid_mask.bool()
        positive = valid & labels.gt(0)
        negative = valid & ~positive
        pos_count = positive.sum(dim=1)
        neg_count = negative.sum(dim=1)
        pos_loss = (F.softplus(-logits) * positive).sum(dim=1) / pos_count.clamp_min(1)
        neg_loss = (F.softplus(logits) * negative).sum(dim=1) / neg_count.clamp_min(1)
        pos_loss = pos_loss * pos_count.gt(0)
        neg_loss = neg_loss * neg_count.gt(0)
        return (pos_loss + float(negative_weight) * neg_loss).mean()

    def _grid_loss(self, logits, labels, mask, negative_weight=None):
        logits = logits.float().reshape(logits.size(0), -1)
        labels = labels.float().reshape(labels.size(0), -1)
        mask = mask.float().reshape(mask.size(0), -1)
        y_pred_pos = -logits - (1 - labels) * 1000000000000.0 - (1 - mask) * 1000000000000.0
        y_pred_neg = logits - labels * 1000000000000.0 - (1 - mask) * 1000000000000.0
        zeros = torch.zeros_like(y_pred_pos[..., :1])
        pos_loss = torch.logsumexp(torch.cat([y_pred_pos, zeros], dim=-1), dim=-1)
        neg_loss = torch.logsumexp(torch.cat([y_pred_neg, zeros], dim=-1), dim=-1)
        if negative_weight is None:
            negative_weight = self.args.grid_negative_weight
        return (pos_loss + float(negative_weight) * neg_loss).mean()

    def _build_span_triplet_candidates(
        self,
        head_spans,
        head_span_mask,
        tail_spans,
        tail_span_mask,
        head_span_logits,
        tail_span_logits,
        rel_logits,
        rel_tail_logits,
        start_pair_mask,
        end_pair_mask,
        gold_triplet_tokens=None,
        gold_triplet_mask=None,
    ):
        batch_size = rel_logits.size(0)
        max_candidates = int(self.args.closed_loop_max_candidates)
        max_gold_triplets = int(self.args.max_gold_triplets)
        candidate_capacity = max_candidates + max_gold_triplets
        candidates = torch.zeros(
            batch_size, candidate_capacity, 4, dtype=torch.long, device=rel_logits.device
        )
        candidate_mask = torch.zeros(
            batch_size, candidate_capacity, dtype=torch.bool, device=rel_logits.device
        )
        (rel_head_links, rel_head_link_mask, _) = self._topk_relation_links(rel_logits, start_pair_mask)
        (rel_tail_links, rel_tail_link_mask, _) = self._topk_relation_links(rel_tail_logits, end_pair_mask)
        for batch_index in range(batch_size):
            subject_by_start = defaultdict(list)
            object_by_start = defaultdict(list)
            for (span, is_valid) in zip(
                head_spans[batch_index].tolist(), head_span_mask[batch_index].tolist()
            ):
                if is_valid:
                    subject_by_start[int(span[0])].append(int(span[1]))
            for (span, is_valid) in zip(
                tail_spans[batch_index].tolist(), tail_span_mask[batch_index].tolist()
            ):
                if is_valid:
                    object_by_start[int(span[0])].append(int(span[1]))
            proposal_rows = []
            seen = set()
            candidate_limit = max_candidates
            tail_link_set = {
                (int(link[0]), int(link[1]))
                for (link, is_valid) in zip(
                    rel_tail_links[batch_index].tolist(), rel_tail_link_mask[batch_index].tolist()
                )
                if is_valid
            }
            candidate_pairs = (
                (int(link[0]), int(link[1]), subject_end, object_end)
                for (link, is_valid) in zip(
                    rel_head_links[batch_index].tolist(), rel_head_link_mask[batch_index].tolist()
                )
                if is_valid
                for subject_end in subject_by_start.get(int(link[0]), [])
                for object_end in object_by_start.get(int(link[1]), [])
                if (subject_end, object_end) in tail_link_set
            )
            for candidate in candidate_pairs:
                (subject_start, object_start, subject_end, object_end) = candidate
                if not (subject_end < object_start or object_end < subject_start):
                    continue
                if candidate in seen:
                    continue
                seen.add(candidate)
                score = (
                    head_span_logits[batch_index, subject_start, subject_end]
                    + tail_span_logits[batch_index, object_start, object_end]
                    + rel_logits[batch_index, subject_start, object_start]
                    + rel_tail_logits[batch_index, subject_end, object_end]
                ) / 4.0
                proposal_rows.append((float(score.detach()), candidate))
            proposal_rows.sort(key=lambda row: row[0], reverse=True)
            for (candidate_index, (_, candidate)) in enumerate(proposal_rows[:candidate_limit]):
                candidates[batch_index, candidate_index] = torch.tensor(
                    candidate, dtype=torch.long, device=rel_logits.device
                )
                candidate_mask[batch_index, candidate_index] = True
        if gold_triplet_tokens is not None and gold_triplet_mask is not None:
            candidate_labels = (
                candidates.unsqueeze(2).eq(gold_triplet_tokens.unsqueeze(1)).all(dim=-1)
                & gold_triplet_mask.unsqueeze(1).bool()
            ).any(dim=-1) & candidate_mask
        else:
            candidate_labels = torch.zeros_like(candidate_mask)
        return (candidates, candidate_mask, candidate_labels)

    @staticmethod
    def _gather_2d(matrix, left_indices, right_indices):
        batch = torch.arange(matrix.size(0), device=matrix.device).unsqueeze(1)
        return matrix[batch, left_indices, right_indices]

    def _score_proposals(
        self,
        rel_logits,
        rel_tail_logits,
        start_pair_mask,
        end_pair_mask,
        head_spans,
        head_span_mask,
        tail_spans,
        tail_span_mask,
        head_span_logits,
        tail_span_logits,
        gold_triplet_tokens=None,
        gold_triplet_mask=None,
    ):
        (candidates, candidate_mask, candidate_labels) = self._build_span_triplet_candidates(
            head_spans,
            head_span_mask,
            tail_spans,
            tail_span_mask,
            head_span_logits,
            tail_span_logits,
            rel_logits,
            rel_tail_logits,
            start_pair_mask,
            end_pair_mask,
            gold_triplet_tokens,
            gold_triplet_mask,
        )
        (subject_start, object_start, subject_end, object_end) = candidates.unbind(dim=-1)
        start_score = self._gather_2d(rel_logits, subject_start, object_start)
        end_score = self._gather_2d(rel_tail_logits, subject_end, object_end)
        subject_span_score = self._gather_2d(head_span_logits, subject_start, subject_end)
        object_span_score = self._gather_2d(tail_span_logits, object_start, object_end)
        candidate_scores = (subject_span_score + object_span_score + start_score + end_score) / 4.0
        candidate_scores = candidate_scores.masked_fill(~candidate_mask, -10000.0)
        return candidates, candidate_mask, candidate_labels, candidate_scores

    def forward(
        self,
        input_ids,
        attention_mask,
        token_type_ids=None,
        context_mask=None,
        main_word_ids=None,
        word_start_mask=None,
        word_end_mask=None,
        head_start_labels=None,
        head_end_labels=None,
        tail_start_labels=None,
        tail_end_labels=None,
        gold_triplet_tokens=None,
        gold_triplet_mask=None,
        rel_labels=None,
        rel_tail_labels=None,
        head_span_labels=None,
        tail_span_labels=None,
    ):
        main_hidden = self.encoder(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
        ).last_hidden_state
        relation_vector = self._marker_hidden(main_hidden, input_ids, self.args.r_token_id)
        (
            grid_hidden,
            target_stream_gate,
            target_stream_gate_logits,
            target_stream_valid,
        ) = self.target_stream(
            main_hidden, relation_vector, context_mask, main_word_ids, self.args.target_stream_residual_floor
        )
        s_marker = self._marker_hidden(main_hidden, input_ids, self.args.s_token_id)
        s_end_marker = self._marker_hidden(main_hidden, input_ids, self.args.s_end_token_id)
        o_marker = self._marker_hidden(main_hidden, input_ids, self.args.o_token_id)
        o_end_marker = self._marker_hidden(main_hidden, input_ids, self.args.o_end_token_id)
        s_anchor = self._condition_marker_with_relation(s_marker, relation_vector)
        s_end_anchor = self._condition_marker_with_relation(s_end_marker, relation_vector)
        o_anchor = self._condition_marker_with_relation(o_marker, relation_vector)
        o_end_anchor = self._condition_marker_with_relation(o_end_marker, relation_vector)
        head_start_boundary_logits = self._boundary_similarity(
            grid_hidden, main_word_ids, word_start_mask, s_anchor
        )
        head_end_boundary_logits = self._boundary_similarity(
            grid_hidden, main_word_ids, word_start_mask, s_end_anchor
        )
        tail_start_boundary_logits = self._boundary_similarity(
            grid_hidden, main_word_ids, word_start_mask, o_anchor
        )
        tail_end_boundary_logits = self._boundary_similarity(
            grid_hidden, main_word_ids, word_start_mask, o_end_anchor
        )
        if target_stream_gate_logits is not None:
            boundary_gate_bias = self.target_stream_boundary_strength * target_stream_gate_logits
            head_start_boundary_logits = head_start_boundary_logits + boundary_gate_bias
            head_end_boundary_logits = head_end_boundary_logits + boundary_gate_bias
            tail_start_boundary_logits = tail_start_boundary_logits + boundary_gate_bias
            tail_end_boundary_logits = tail_end_boundary_logits + boundary_gate_bias
        head_start_hidden = self.grid_head_start_conditioner(grid_hidden, s_anchor)
        tail_start_hidden = self.grid_tail_start_conditioner(grid_hidden, o_anchor)
        head_end_hidden = self.grid_head_end_conditioner(grid_hidden, s_end_anchor)
        tail_end_hidden = self.grid_tail_end_conditioner(grid_hidden, o_end_anchor)
        head_span_logits = self.head_span_bif(head_start_hidden, head_end_hidden)
        tail_span_logits = self.tail_span_bif(tail_start_hidden, tail_end_hidden)
        rel_logits = self.rel_bif(head_start_hidden, tail_start_hidden)
        rel_tail_logits = self.rel_tail_bif(head_end_hidden, tail_end_hidden)
        if target_stream_gate_logits is not None:
            pair_gate_bias = (
                self.target_stream_grid_strength
                * 0.5
                * (target_stream_gate_logits.unsqueeze(2) + target_stream_gate_logits.unsqueeze(1))
            )
            head_span_logits = head_span_logits + pair_gate_bias
            tail_span_logits = tail_span_logits + pair_gate_bias
            rel_logits = rel_logits + pair_gate_bias
            rel_tail_logits = rel_tail_logits + pair_gate_bias
        if word_end_mask is None:
            next_word_ids = torch.cat(
                [main_word_ids[:, 1:], main_word_ids.new_full((main_word_ids.size(0), 1), -1)], dim=1
            )
            word_end_mask = context_mask.bool() & main_word_ids.ne(next_word_ids)
        valid_entity_span = self._entity_span_mask(
            context_mask, word_start_mask, word_end_mask, main_word_ids
        )
        (head_span_candidates, head_span_candidate_mask, _) = self._topk_entity_spans(
            head_span_logits, valid_entity_span
        )
        (tail_span_candidates, tail_span_candidate_mask, _) = self._topk_entity_spans(
            tail_span_logits, valid_entity_span
        )
        sequence_length = input_ids.size(1)
        (predicted_pair_mask, predicted_tail_pair_mask) = self._span_pair_masks(
            head_span_candidates,
            head_span_candidate_mask,
            tail_span_candidates,
            tail_span_candidate_mask,
            sequence_length,
        )
        total_loss = None
        boundary_loss = None
        boundary_labels = (head_start_labels, head_end_labels, tail_start_labels, tail_end_labels)
        if all((label is not None for label in boundary_labels)):
            boundary_valid_mask = context_mask.bool() & word_start_mask.bool()
            boundary_losses = (
                self._binary_token_loss(
                    head_start_boundary_logits,
                    head_start_labels,
                    boundary_valid_mask,
                    self.args.boundary_negative_weight,
                ),
                self._binary_token_loss(
                    head_end_boundary_logits,
                    head_end_labels,
                    boundary_valid_mask,
                    self.args.boundary_negative_weight,
                ),
                self._binary_token_loss(
                    tail_start_boundary_logits,
                    tail_start_labels,
                    boundary_valid_mask,
                    self.args.boundary_negative_weight,
                ),
                self._binary_token_loss(
                    tail_end_boundary_logits,
                    tail_end_labels,
                    boundary_valid_mask,
                    self.args.boundary_negative_weight,
                ),
            )
            boundary_loss = sum(boundary_losses) / len(boundary_losses)
        (
            rerank_candidate_tokens,
            rerank_candidate_mask,
            rerank_candidate_labels,
            rerank_candidate_scores,
        ) = self._score_proposals(
            rel_logits,
            rel_tail_logits,
            predicted_pair_mask,
            predicted_tail_pair_mask,
            head_span_candidates,
            head_span_candidate_mask,
            tail_span_candidates,
            tail_span_candidate_mask,
            head_span_logits,
            tail_span_logits,
            gold_triplet_tokens,
            gold_triplet_mask,
        )
        if rel_labels is not None and (rel_tail_labels is not None):
            valid_start_tokens = context_mask.bool() & word_start_mask.bool()
            valid_end_tokens = context_mask.bool() & word_end_mask.bool()
            full_head_grid = valid_start_tokens.unsqueeze(2) & valid_start_tokens.unsqueeze(1)
            full_tail_grid = valid_end_tokens.unsqueeze(2) & valid_end_tokens.unsqueeze(1)
            head_grid_loss = self._grid_loss(rel_logits, rel_labels, full_head_grid)
            tail_grid_loss = self._grid_loss(rel_tail_logits, rel_tail_labels, full_tail_grid)
            grid_loss = (head_grid_loss + tail_grid_loss) / 2.0
            span_negative_weight = float(self.args.entity_span_negative_weight)
            head_entity_span_loss = self._grid_loss(
                head_span_logits, head_span_labels, valid_entity_span, span_negative_weight
            )
            tail_entity_span_loss = self._grid_loss(
                tail_span_logits, tail_span_labels, valid_entity_span, span_negative_weight
            )
            entity_span_loss = (head_entity_span_loss + tail_entity_span_loss) / 2.0
            total_loss = grid_loss + float(self.args.entity_span_loss_weight) * entity_span_loss
            if boundary_loss is not None:
                boundary_aux_loss_weight = float(self.args.boundary_aux_loss_weight)
                total_loss = total_loss + boundary_aux_loss_weight * boundary_loss
            if target_stream_gate_logits is not None:
                gate_valid = target_stream_valid & word_start_mask.bool()
                gold_subject = head_start_labels.gt(0) | head_end_labels.gt(0)
                gold_object = tail_start_labels.gt(0) | tail_end_labels.gt(0)
                gold_evidence = gold_subject | gold_object
                target_stream_gate_loss = self._binary_token_loss(
                    target_stream_gate_logits,
                    gold_evidence,
                    gate_valid,
                    self.args.target_stream_gate_negative_weight,
                )
                positive_query = gold_evidence.any(dim=1)
                negative_query = ~positive_query
                gate_valid_float = gate_valid.to(target_stream_gate.dtype)
                per_query_gate = (target_stream_gate * gate_valid_float).sum(dim=1) / gate_valid.sum(
                    dim=1
                ).clamp_min(1)
                if negative_query.any():
                    target_stream_background_loss = per_query_gate[negative_query].square().mean()
                else:
                    target_stream_background_loss = per_query_gate.sum() * 0.0
                if positive_query.any():
                    target_stream_sparsity_loss = per_query_gate[positive_query].mean()
                else:
                    target_stream_sparsity_loss = per_query_gate.sum() * 0.0
                adjacent_valid = (
                    gate_valid[:, 1:]
                    & gate_valid[:, :-1]
                    & main_word_ids[:, 1:].eq(main_word_ids[:, :-1] + 1)
                )
                gate_delta = (target_stream_gate[:, 1:] - target_stream_gate[:, :-1]).abs()
                target_stream_continuity_loss = (
                    gate_delta * adjacent_valid
                ).sum() / adjacent_valid.sum().clamp_min(1)
                total_loss = (
                    total_loss
                    + float(self.args.target_stream_gate_loss_weight) * target_stream_gate_loss
                    + float(self.args.target_stream_background_loss_weight) * target_stream_background_loss
                    + float(self.args.target_stream_sparsity_loss_weight) * target_stream_sparsity_loss
                    + float(self.args.target_stream_continuity_loss_weight) * target_stream_continuity_loss
                )
        return GridRelationOutput(
            loss=total_loss,
            rerank_candidate_tokens=rerank_candidate_tokens,
            rerank_candidate_mask=rerank_candidate_mask,
            rerank_candidate_labels=rerank_candidate_labels,
            rerank_candidate_scores=rerank_candidate_scores,
        )
