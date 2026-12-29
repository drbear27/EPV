"""Candidate-specific questions, cross-encoder scores and ranking losses."""
import os
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from collections import defaultdict
from modeling import candidate_spans_compete
from utils import BaseGridDataset

CROSS_VERIFIER_MARKER_SEEDS = {
    "[SUBJ]": "start of subject entity",
    "[/SUBJ]": "end of subject entity",
    "[OBJ]": "start of object entity",
    "[/OBJ]": "end of object entity",
}
CROSS_VERIFIER_CANDIDATE_QUERY_MARKER_SEEDS = {
    "[HEAD]": "subject entity placeholder",
    "[TAIL]": "object entity placeholder",
}


class Verification:
    """Mark both mentions, jointly encode the question and sentence, and rank candidates."""

    def _initialize_cross_encoder_verifier(self):
        if self.cross_verifier_encoder is not None:
            return
        encoder_name = str(self.args.cross_verifier_encoder_name)
        self.cross_verifier_tokenizer = AutoTokenizer.from_pretrained(
            encoder_name, use_fast=True, clean_up_tokenization_spaces=False
        )
        self.cross_verifier_encoder = AutoModel.from_pretrained(encoder_name).float()
        marker_seeds = dict(CROSS_VERIFIER_MARKER_SEEDS)
        marker_seeds.update(CROSS_VERIFIER_CANDIDATE_QUERY_MARKER_SEEDS)
        self.cross_verifier_tokenizer.add_special_tokens({"additional_special_tokens": list(marker_seeds)})
        self.cross_verifier_encoder.resize_token_embeddings(len(self.cross_verifier_tokenizer))
        embeddings = self.cross_verifier_encoder.get_input_embeddings().weight

        with torch.no_grad():
            for (marker, seed_phrase) in marker_seeds.items():
                marker_id = self.cross_verifier_tokenizer.convert_tokens_to_ids(marker)
                seed_ids = self.cross_verifier_tokenizer(seed_phrase, add_special_tokens=False)["input_ids"]
                if not seed_ids:
                    raise ValueError(
                        f"Cannot tokenize Cross-Encoder marker seed phrase for {marker}: {seed_phrase}"
                    )
                seed_tensor = torch.tensor(seed_ids, device=embeddings.device)
                seed_embeddings = embeddings.index_select(0, seed_tensor)
                semantic_mean = seed_embeddings.mean(dim=0)
                target_norm = seed_embeddings.norm(dim=-1).mean()
                semantic_mean = semantic_mean * (target_norm / semantic_mean.norm().clamp_min(1e-12))
                embeddings[marker_id].copy_(semantic_mean)
                self.cross_verifier_marker_ids[marker] = int(marker_id)
        self.cross_verifier_encoder.to(self.args.device)
        hidden_size = self.cross_verifier_encoder.config.hidden_size
        cross_feature_count = 5
        self.cross_verifier_head = (
            nn.Sequential(
                nn.LayerNorm(hidden_size * cross_feature_count),
                nn.Linear(hidden_size * cross_feature_count, int(self.args.cross_verifier_hidden_size)),
                nn.GELU(),
                nn.Dropout(float(self.args.cross_verifier_dropout)),
                nn.Linear(int(self.args.cross_verifier_hidden_size), 1),
            )
            .float()
            .to(self.args.device)
        )

    def load_cross_encoder_verifier(self, checkpoint_path):
        self._initialize_cross_encoder_verifier()
        state = torch.load(checkpoint_path, map_location=self.args.device, weights_only=True)
        if not state.get("candidate_explicit_query") or state["marker_ids"] != self.cross_verifier_marker_ids:
            raise ValueError("Expected EPV question verifier with matching marker vocabulary")
        self.cross_verifier_encoder.load_state_dict(state["cross_verifier_encoder"])
        self.cross_verifier_head.load_state_dict(state["cross_verifier_head"])
        self.cross_verifier_encoder.float().eval()
        self.cross_verifier_head.float().eval()
        for parameter in self.cross_verifier_encoder.parameters():
            parameter.requires_grad_(False)
        for parameter in self.cross_verifier_head.parameters():
            parameter.requires_grad_(False)

    def _configure_cross_verifier_trainable_parameters(self):
        encoder_named = list(self.cross_verifier_encoder.named_parameters())
        no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
        head_named = list(self.cross_verifier_head.named_parameters())
        parameter_groups = []

        def append_group(named_parameters, lr, weight_decay, use_decay):
            parameters = [
                parameter
                for (name, parameter) in named_parameters
                if any((item in name for item in no_decay)) != use_decay
            ]
            if parameters:
                parameter_groups.append(
                    {"params": parameters, "lr": float(lr), "weight_decay": float(weight_decay)}
                )

        append_group(encoder_named, self.args.cross_verifier_encoder_lr, self.args.encoder_weight_decay, True)
        append_group(encoder_named, self.args.cross_verifier_encoder_lr, 0.0, False)
        append_group(head_named, self.args.cross_verifier_head_lr, self.args.others_weight_decay, True)
        append_group(head_named, self.args.cross_verifier_head_lr, 0.0, False)
        return parameter_groups

    @staticmethod
    def _candidate_marked_context(context_tokens, subject_span, object_span):
        (subject_start, subject_end) = subject_span
        (object_start, object_end) = object_span
        if not (
            0 <= subject_start <= subject_end < len(context_tokens)
            and 0 <= object_start <= object_end < len(context_tokens)
        ):
            return None
        if not (subject_end < object_start or object_end < subject_start):
            return None
        marked = list(context_tokens)
        replacements = [
            (subject_start, subject_end, "[SUBJ]", "[/SUBJ]"),
            (object_start, object_end, "[OBJ]", "[/OBJ]"),
        ]
        for (start, end, left_marker, right_marker) in sorted(
            replacements, key=lambda item: item[0], reverse=True
        ):
            marked[start : end + 1] = [left_marker, *marked[start : end + 1], right_marker]
        return marked

    def _cross_verifier_query_words(self, item_meta, subject_tokens=None, object_tokens=None):
        parts = item_meta["candidate_verification_parts"]
        if subject_tokens is None:
            subject_tokens = ["{subject_text}"]
        if object_tokens is None:
            object_tokens = ["{object_text}"]
        query_text = f"""Do subject "{' '.join(subject_tokens)}" ({parts['head_role']}) and object "{' '.join(object_tokens)}" ({parts['tail_role']}) express "{parts['relation_label']}"? Definition: {parts['compact_definition']}"""
        return query_text.split()

    def _semantic_hard_negative_map(self, training_relations):
        """Build a frozen semantic neighbor list over TRAIN relations only."""
        query_builder = BaseGridDataset(self.args, self.cross_verifier_tokenizer, self.raw_templates)
        relations = [
            relation
            for relation in sorted(set(training_relations))
            if relation in query_builder.relation_declarative_queries
        ]
        if len(relations) < 2:
            return {}
        descriptions = [query_builder.relation_declarative_queries[relation] for relation in relations]
        was_training = self.cross_verifier_encoder.training
        self.cross_verifier_encoder.eval()
        vectors = []
        encode_batch_size = max(min(int(self.args.cross_verifier_batch_size), 64), 1)
        with torch.inference_mode():
            for start in range(0, len(relations), encode_batch_size):
                encoded = self.cross_verifier_tokenizer(
                    descriptions[start : start + encode_batch_size],
                    padding=True,
                    truncation=True,
                    max_length=self.args.max_length,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self.args.device) for (key, value) in encoded.items()}
                hidden = self.cross_verifier_encoder(**encoded).last_hidden_state.float()
                mask = encoded["attention_mask"].bool()
                content_mask = mask.clone()
                content_mask[:, 0] = False
                lengths = mask.sum(dim=1)
                for (row, length) in enumerate(lengths.tolist()):
                    if length > 1:
                        content_mask[row, length - 1] = False
                safe_mask = torch.where(content_mask.any(dim=1, keepdim=True), content_mask, mask)
                pooled = (hidden * safe_mask.unsqueeze(-1)).sum(dim=1) / safe_mask.sum(
                    dim=1, keepdim=True
                ).clamp_min(1)
                vectors.append(F.normalize(pooled, dim=-1).cpu())
        if was_training:
            self.cross_verifier_encoder.train()
        vectors = torch.cat(vectors, dim=0)
        similarity = vectors @ vectors.transpose(0, 1)
        hard_map = {}
        for (row, relation) in enumerate(relations):
            order = torch.argsort(similarity[row], descending=True).tolist()
            hard_map[relation] = [relations[index] for index in order if index != row]
        preview = []
        for relation in relations[: min(5, len(relations))]:
            preview.append(f"{relation}->" + ",".join(hard_map[relation][:3]))
        return hard_map

    def _cross_verifier_records(self, meta, main_word_ids, candidate_tokens, candidate_mask):
        records = []
        candidate_tokens = candidate_tokens.detach().cpu()
        candidate_mask = candidate_mask.detach().cpu()
        main_word_ids = main_word_ids.detach().cpu()
        for (batch_index, item_meta) in enumerate(meta):
            context_tokens = item_meta.get("context_tokens", [])
            if not context_tokens:
                continue
            valid_indices = candidate_mask[batch_index].nonzero(as_tuple=False).flatten().tolist()
            for candidate_index in valid_indices:
                (subject_start, object_start, subject_end, object_end) = candidate_tokens[
                    batch_index, candidate_index
                ].tolist()
                token_indices = [subject_start, object_start, subject_end, object_end]
                if any(
                    (token_index < 0 or token_index >= main_word_ids.size(1) for token_index in token_indices)
                ):
                    continue
                subject_word_span = (
                    int(main_word_ids[batch_index, subject_start]),
                    int(main_word_ids[batch_index, subject_end]),
                )
                object_word_span = (
                    int(main_word_ids[batch_index, object_start]),
                    int(main_word_ids[batch_index, object_end]),
                )
                query_words = self._cross_verifier_query_words(
                    item_meta,
                    context_tokens[subject_word_span[0] : subject_word_span[1] + 1],
                    context_tokens[object_word_span[0] : object_word_span[1] + 1],
                )
                marked_context = self._candidate_marked_context(
                    context_tokens, subject_word_span, object_word_span
                )
                if marked_context is None:
                    continue
                records.append(
                    {
                        "batch_index": batch_index,
                        "candidate_index": candidate_index,
                        "query_words": query_words,
                        "context_words": marked_context,
                    }
                )
        return records

    def _cross_verifier_scores(self, meta, main_word_ids, candidate_tokens, candidate_mask):
        if self.cross_verifier_encoder is None or self.cross_verifier_head is None:
            return (None, None)
        records = self._cross_verifier_records(meta, main_word_ids, candidate_tokens, candidate_mask)
        score_matrix = torch.full(
            candidate_mask.shape, -10000.0, dtype=torch.float32, device=self.args.device
        )
        valid_record_mask = torch.zeros_like(candidate_mask, dtype=torch.bool)
        if not records:
            return (score_matrix, valid_record_mask)
        score_chunks = []
        batch_size = max(int(self.args.cross_verifier_batch_size), 1)
        marker_order = ["[SUBJ]", "[/SUBJ]", "[OBJ]", "[/OBJ]"]
        for start in range(0, len(records), batch_size):
            chunk = records[start : start + batch_size]
            encoded_batch = self.cross_verifier_tokenizer(
                [record["query_words"] for record in chunk],
                [record["context_words"] for record in chunk],
                is_split_into_words=True,
                padding=True,
                truncation="only_second",
                max_length=self.args.max_length,
                return_tensors="pt",
            )
            encoded = {
                key: value.to(self.args.device, non_blocking=bool(self.args.pin_memory))
                for (key, value) in encoded_batch.items()
            }
            with torch.amp.autocast(self.device_type, dtype=torch.float16, enabled=self.use_amp):
                encoder_outputs = self.cross_verifier_encoder(
                    **encoded, output_attentions=False, return_dict=True
                )
                hidden = encoder_outputs.last_hidden_state
                marker_vectors = []
                for marker in marker_order:
                    marker_id = self.cross_verifier_marker_ids[marker]
                    marker_mask = encoded["input_ids"].eq(marker_id)
                    if not marker_mask.any(dim=1).all():
                        raise RuntimeError(f"Cross-Encoder marker {marker} was truncated or missing.")
                    positions = marker_mask.float().argmax(dim=1)
                    row_indices = torch.arange(hidden.size(0), device=hidden.device)
                    marker_vectors.append(hidden[row_indices, positions])
                features = [hidden[:, 0], *marker_vectors]
                features = torch.cat(features, dim=-1)
                score_chunks.append(self.cross_verifier_head(features).squeeze(-1))
        scores = torch.cat(score_chunks, dim=0).float()
        rows = torch.tensor(
            [record["batch_index"] for record in records], device=self.args.device, dtype=torch.long
        )
        columns = torch.tensor(
            [record["candidate_index"] for record in records], device=self.args.device, dtype=torch.long
        )
        score_matrix[rows, columns] = scores
        valid_record_mask[rows, columns] = True
        return (score_matrix, valid_record_mask)

    @staticmethod
    def _query_supervision_masks(labels, valid_mask, meta):
        """Separate recoverable positives from genuine negative queries.

        A positive relation query can have no positive candidate because the
        frozen Stage-1 proposal pool missed its gold span.  Such a row is not
        a negative relation and must be ignored by query/threshold losses.
        """
        valid_mask = valid_mask.bool()
        positive_mask = valid_mask & labels.bool()
        relation_present = torch.tensor(
            [bool(item["query_has_gold_relation"]) for item in meta], device=labels.device, dtype=torch.bool
        )
        has_valid_candidate = valid_mask.any(dim=1)
        recoverable_positive = positive_mask.any(dim=1)
        true_negative = has_valid_candidate & ~relation_present
        unrecoverable_positive = has_valid_candidate & relation_present & ~recoverable_positive
        supervised_candidate_mask = valid_mask & ~unrecoverable_positive.unsqueeze(1)
        return {
            "relation_present": relation_present,
            "recoverable_positive": recoverable_positive,
            "true_negative": true_negative,
            "unrecoverable_positive": unrecoverable_positive,
            "supervised_candidate_mask": supervised_candidate_mask,
        }

    def _negative_topk_softplus(self, logits, negative_mask):
        """Per-query loss dominated by the candidates that can pass decode."""
        negative_mask = negative_mask.bool()
        requested_k = int(self.args.cross_verifier_negative_top_k)
        if requested_k <= 0:
            losses = F.softplus(logits) * negative_mask
            return losses.sum(dim=1) / negative_mask.sum(dim=1).clamp_min(1)
        width = logits.size(1)
        take_k = min(max(requested_k, 1), width)
        masked_logits = logits.masked_fill(~negative_mask, -10000.0)
        top_values = torch.topk(masked_logits, k=take_k, dim=1).values
        active_count = negative_mask.sum(dim=1).clamp(max=take_k)
        top_mask = torch.arange(take_k, device=logits.device).unsqueeze(0) < active_count.unsqueeze(1)
        losses = F.softplus(top_values) * top_mask
        return losses.sum(dim=1) / active_count.clamp_min(1)

    def _cross_verifier_loss(self, scores, labels, valid_mask, true_negative_queries=None):
        valid_mask = valid_mask.bool()
        positive_mask = valid_mask & labels.bool()
        negative_mask = valid_mask & ~positive_mask
        temperature = max(float(self.args.cross_verifier_temperature), 0.0001)
        margin = float(self.args.cross_verifier_margin)
        positive_queries = positive_mask.any(dim=1)
        if positive_queries.any():
            negative_lse = torch.logsumexp(
                ((scores + margin) / temperature).masked_fill(~negative_mask, -10000.0), dim=1
            )
            positive_losses = F.softplus(negative_lse.unsqueeze(1) - scores / temperature) * positive_mask
            positive_loss = positive_losses.sum(dim=1) / positive_mask.sum(dim=1).clamp_min(1)
            positive_loss = positive_loss[positive_queries].mean()
        else:
            positive_loss = scores.sum() * 0.0
        if true_negative_queries is None:
            negative_queries = valid_mask.any(dim=1) & ~positive_queries
        else:
            negative_queries = valid_mask.any(dim=1) & true_negative_queries.bool()
        if negative_queries.any():
            negative_loss = self._negative_topk_softplus(scores, negative_mask)
            negative_loss = negative_loss[negative_queries].mean()
        else:
            negative_loss = scores.sum() * 0.0
        return positive_loss + float(self.args.cross_verifier_negative_query_weight) * negative_loss

    def _sentence_global_rank_loss(self, scores, labels, valid_mask, meta):
        """Listwise surrogate for the final sentence-level global ranking."""
        grouped_rows = defaultdict(list)
        for (row, item) in enumerate(meta):
            grouped_rows[int(item["source_id"])].append(row)
        losses_by_type = {True: [], False: []}
        temperature = max(float(self.args.cross_verifier_temperature), 0.0001)
        margin = float(self.args.joint_decode_sentence_margin)
        for rows in grouped_rows.values():
            group_scores = scores[rows].reshape(-1)
            group_valid = valid_mask[rows].reshape(-1).bool()
            group_labels = labels[rows].reshape(-1).bool() & group_valid
            negatives = group_valid & ~group_labels
            if not group_labels.any() or not negatives.any():
                continue
            negative_lse = torch.logsumexp((group_scores[negatives] + margin) / temperature, dim=0)
            losses_by_type[bool(meta[rows[0]]["is_single"])].append(
                F.softplus(negative_lse - group_scores[group_labels] / temperature).mean()
            )
        return self._sentence_type_balanced_mean(losses_by_type, scores)

    def _sentence_type_balanced_mean(self, losses_by_type, reference):
        """Prevent rare multi sentences from vanishing in a global mean.

        Gold single/multi labels are used only to balance training losses; no
        such label is consumed by scoring or inference.
        """
        weights = {
            True: float(self.args.joint_decode_single_sentence_weight),
            False: float(self.args.joint_decode_multi_sentence_weight),
        }
        weighted = []
        active_weights = []
        for (is_single, losses) in losses_by_type.items():
            weight = weights[is_single]
            if losses and weight > 0.0:
                weighted.append(weight * torch.stack(losses).mean())
                active_weights.append(weight)
        if not weighted:
            return reference.sum() * 0.0
        return torch.stack(weighted).sum() / sum(active_weights)

    def _sentence_count_loss(self, scores, thresholds, labels, valid_mask, meta):
        """Soft cardinality target used by final multi-triplet decoding."""
        grouped_rows = defaultdict(list)
        for (row, item) in enumerate(meta):
            grouped_rows[int(item["source_id"])].append(row)
        losses_by_type = {True: [], False: []}
        temperature = max(float(self.args.joint_decode_count_temperature), 0.0001)
        for rows in grouped_rows.values():
            group_valid = valid_mask[rows].bool()
            if not group_valid.any():
                continue
            target_count = int(meta[rows[0]]["gold_triplet_count"])
            recoverable_count = int((labels[rows].bool() & group_valid).sum().item())
            if recoverable_count != target_count:
                continue
            relative = (scores[rows] - thresholds[rows].unsqueeze(1)) / temperature
            predicted_count = (torch.sigmoid(relative) * group_valid).sum()
            target_count_tensor = scores.new_tensor(float(target_count))
            normalizer = target_count_tensor.clamp_min(1.0)
            losses_by_type[bool(meta[rows[0]]["is_single"])].append(
                F.smooth_l1_loss(predicted_count / normalizer, target_count_tensor / normalizer)
            )
        return self._sentence_type_balanced_mean(losses_by_type, scores)

    def _candidate_confusion_loss(self, scores, labels, valid_mask, candidate_tokens):
        """Emphasize negatives that overlap/share an entity with gold."""
        category_losses = {"boundary": [], "shared_head": [], "shared_tail": [], "role_swap": []}
        margin = float(self.args.joint_decode_sentence_margin)
        overlap = float(self.args.local_nms_overlap_threshold)
        tokens_cpu = candidate_tokens.detach().cpu()
        positive_mask_cpu = (valid_mask.bool() & labels.bool()).detach().cpu()
        negative_mask_cpu = (valid_mask.bool() & ~labels.bool()).detach().cpu()
        for row in range(scores.size(0)):
            positive_indices = positive_mask_cpu[row].nonzero(as_tuple=False).flatten().tolist()
            negative_indices = negative_mask_cpu[row].nonzero(as_tuple=False).flatten().tolist()
            for positive_index in positive_indices:
                (p_sh, p_oh, p_st, p_ot) = tokens_cpu[row, positive_index].tolist()
                positive_head = (p_sh, p_st)
                positive_tail = (p_oh, p_ot)
                for negative_index in negative_indices:
                    (n_sh, n_oh, n_st, n_ot) = tokens_cpu[row, negative_index].tolist()
                    negative_head = (n_sh, n_st)
                    negative_tail = (n_oh, n_ot)
                    if negative_head == positive_tail and negative_tail == positive_head:
                        category = "role_swap"
                    elif negative_head == positive_head:
                        category = "shared_head"
                    elif negative_tail == positive_tail:
                        category = "shared_tail"
                    elif candidate_spans_compete(
                        positive_head, positive_tail, negative_head, negative_tail, overlap
                    ):
                        category = "boundary"
                    else:
                        continue
                    category_losses[category].append(
                        F.softplus(scores[row, negative_index] - scores[row, positive_index] + margin)
                    )
        category_weights = {
            "boundary": float(self.args.joint_decode_boundary_confusion_weight),
            "shared_head": float(self.args.joint_decode_shared_head_confusion_weight),
            "shared_tail": float(self.args.joint_decode_shared_tail_confusion_weight),
            "role_swap": float(self.args.joint_decode_role_swap_confusion_weight),
        }
        weighted_losses = []
        active_weights = []
        for (category, losses) in category_losses.items():
            weight = category_weights[category]
            if losses and weight > 0.0:
                weighted_losses.append(weight * torch.stack(losses).mean())
                active_weights.append(weight)
        if not weighted_losses:
            return scores.sum() * 0.0
        return torch.stack(weighted_losses).sum() / sum(active_weights)

    def _pure_sbase_loss(self, base_scores, labels, valid_mask, candidate_tokens, meta):
        """Train an independent semantic expert without Sgrid leakage.

        Every objective in this stage consumes ``base_scores`` only. Sgrid,
        static fusion, threshold calibration, and cardinality supervision are
        intentionally deferred until both experts have been frozen.
        """
        supervision = self._query_supervision_masks(labels, valid_mask, meta)
        supervised_candidate_mask = supervision["supervised_candidate_mask"]
        query_rank = self._cross_verifier_loss(
            base_scores, labels, supervised_candidate_mask, true_negative_queries=supervision["true_negative"]
        )
        sentence_rank = self._sentence_global_rank_loss(base_scores, labels, supervised_candidate_mask, meta)
        confusion = self._candidate_confusion_loss(
            base_scores, labels, supervised_candidate_mask, candidate_tokens
        )
        total = (
            float(self.args.joint_decode_query_rank_weight) * query_rank
            + float(self.args.joint_decode_sentence_rank_weight) * sentence_rank
            + float(self.args.joint_decode_confusion_weight) * confusion
        )
        return (
            total,
            {
                "query": query_rank.detach(),
                "sentence": sentence_rank.detach(),
                "confusion": confusion.detach(),
                "recoverable": supervision["recoverable_positive"].sum().detach(),
                "unrecoverable": supervision["unrecoverable_positive"].sum().detach(),
                "true_negative": supervision["true_negative"].sum().detach(),
            },
        )

    def _stage1_sgrid_rank_loss(self, grid_scores, labels, valid_mask, meta, query_weight, sentence_weight):
        """Rank natural Stage-1 candidates with the raw four-grid mean."""
        supervision = self._query_supervision_masks(labels, valid_mask, meta)
        supervised_candidate_mask = supervision["supervised_candidate_mask"]
        query_rank = self._cross_verifier_loss(
            grid_scores, labels, supervised_candidate_mask, true_negative_queries=supervision["true_negative"]
        )
        sentence_rank = self._sentence_global_rank_loss(grid_scores, labels, supervised_candidate_mask, meta)
        total = float(query_weight) * query_rank + float(sentence_weight) * sentence_rank
        return (
            total,
            {
                "query": query_rank.detach(),
                "sentence": sentence_rank.detach(),
                "recoverable": supervision["recoverable_positive"].sum().detach(),
                "unrecoverable": supervision["unrecoverable_positive"].sum().detach(),
                "true_negative": supervision["true_negative"].sum().detach(),
            },
        )

    def train_cross_encoder_verifier_warmup(self):
        self._initialize_cross_encoder_verifier()
        (loader, _) = self._training_loader()
        self.model.requires_grad_(False)
        parameter_groups = self._configure_cross_verifier_trainable_parameters()
        optimizer = torch.optim.AdamW(parameter_groups)
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        proposal_excluded = {
            "meta",
            "rel_labels",
            "rel_tail_labels",
            "head_span_labels",
            "tail_span_labels",
            "head_start_labels",
            "head_end_labels",
            "tail_start_labels",
            "tail_end_labels",
        }
        for epoch in range(int(self.args.cross_verifier_warmup_epochs)):
            self.model.eval()
            self.cross_verifier_encoder.train()
            self.cross_verifier_head.train()
            pbar = tqdm(loader, desc="Verifier")
            for (step, batch) in enumerate(pbar, start=1):
                optimizer.zero_grad(set_to_none=True)
                proposal_inputs = {
                    key: value.to(self.args.device, non_blocking=bool(self.args.pin_memory))
                    for (key, value) in batch.items()
                    if key not in proposal_excluded
                }
                with torch.inference_mode(), torch.amp.autocast(
                    self.device_type, dtype=torch.float16, enabled=self.use_amp
                ):
                    proposals = self.model(**proposal_inputs)
                (scores, record_mask) = self._cross_verifier_scores(
                    batch["meta"],
                    batch["main_word_ids"],
                    proposals.rerank_candidate_tokens,
                    proposals.rerank_candidate_mask,
                )
                valid_mask = proposals.rerank_candidate_mask & record_mask
                labels = proposals.rerank_candidate_labels & valid_mask
                if not valid_mask.any():
                    continue
                (loss, _) = self._pure_sbase_loss(
                    scores, labels, valid_mask, proposals.rerank_candidate_tokens, batch["meta"]
                )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                trainable = [parameter for group in optimizer.param_groups for parameter in group["params"]]
                torch.nn.utils.clip_grad_norm_(trainable, self.args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                pbar.set_postfix(loss=loss.item())
        save_dir = os.path.join(
            self.args.output_dir, os.path.basename(os.path.normpath(self.args.dataset)), f"seed_{self.seed}"
        )
        os.makedirs(save_dir, exist_ok=True)
        checkpoint_path = os.path.join(save_dir, "joint_rank_decode.pt")
        torch.save(
            dict(
                cross_verifier_encoder=self.cross_verifier_encoder.state_dict(),
                cross_verifier_head=self.cross_verifier_head.state_dict(),
                marker_ids=self.cross_verifier_marker_ids,
                candidate_explicit_query=True,
            ),
            checkpoint_path,
        )
