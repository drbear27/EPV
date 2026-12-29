"""Align relation prompts, word spans and token grids for training and inference."""
import random
from collections import defaultdict
import torch
from torch.utils.data import Dataset, Sampler


class BaseGridDataset(Dataset):
    DESCRIPTION_DELIMITER = ["is", "a", "relation", "where"]

    def __init__(self, args, tokenizer, raw_templates):
        self.args = args
        self.tokenizer = tokenizer
        self.relation_queries = {}
        self.relation_declarative_queries = {}
        self.relation_candidate_verification_parts = {}
        for relation_info in raw_templates:
            relation = str(relation_info["relation"]).strip()
            head_items = [str(item).strip() for item in relation_info.get("h", []) if str(item).strip()]
            tail_items = [str(item).strip() for item in relation_info.get("t", []) if str(item).strip()]
            head_role = " / ".join(head_items) or "head entity"
            tail_role = " / ".join(tail_items) or "tail entity"
            (relation_label, relation_body) = self._relation_description_parts(relation_info)
            self.relation_queries[
                relation
            ] = f"Find the [h] {head_role} [/h] and [t] {tail_role} [/t] for relation [R] {relation_label} [/R] : {' '.join(relation_body)}"
            # Hard-negative mining compares relation descriptions before candidate verification.
            declarative_body = []
            for token in relation_body:
                if token in {"[s]", "[/s]", "[o]", "[/o]"}:
                    continue
                if token == "[HEAD]":
                    declarative_body.extend(["the", "subject", "entity"])
                elif token == "[TAIL]":
                    declarative_body.extend(["the", "object", "entity"])
                else:
                    declarative_body.append(token)
            self.relation_declarative_queries[relation] = (
                f"Relation : {relation_label} . "
                f"Subject role : {head_role} . "
                f"Object role : {tail_role} . "
                f"Definition : {' '.join(declarative_body)}"
            )
            compact_body = [token for token in relation_body if token not in {"[s]", "[/s]", "[o]", "[/o]"}]
            self.relation_candidate_verification_parts[relation] = {
                "relation_label": relation_label,
                "head_role": head_role,
                "tail_role": tail_role,
                "compact_definition": " ".join(compact_body),
            }
        self.all_relations = sorted(self.relation_queries)

    @classmethod
    def _relation_description_parts(cls, relation_info):
        relation = str(relation_info["relation"]).strip()
        description = [str(token) for token in relation_info.get("description", [])]
        delimiter = cls.DESCRIPTION_DELIMITER
        delimiter_start = next(
            (
                index
                for index in range(len(description) - len(delimiter) + 1)
                if description[index : index + len(delimiter)] == delimiter
            ),
            None,
        )
        if delimiter_start is None:
            raise ValueError(f"Relation description must contain 'is a relation where': {relation}")
        relation_label = " ".join(description[:delimiter_start]).strip()
        if relation_label != relation:
            raise ValueError(
                f"Description label mismatch: relation={relation!r}, description_label={relation_label!r}"
            )
        body_start = delimiter_start + len(delimiter)
        head_positions = sorted({int(pos) for pos in relation_info.get("head_pos", [])})
        tail_positions = sorted({int(pos) for pos in relation_info.get("tail_pos", [])})
        if not head_positions or not tail_positions:
            raise ValueError(f"Missing head_pos/tail_pos for relation: {relation}")

        def role_span(positions, role_name):
            (start, end) = (positions[0], positions[-1] + 1)
            if start < body_start or end > len(description):
                raise ValueError(f"Invalid {role_name} role positions for relation: {relation}")
            separators = {",", "or"}
            marked = set(positions)
            for index in range(start, end):
                if index not in marked and description[index] not in separators:
                    raise ValueError(
                        f"Non-role token inside {role_name} role group for {relation}: {description[index]!r}"
                    )
            return (start, end)

        (head_start, head_end) = role_span(head_positions, "head")
        (tail_start, tail_end) = role_span(tail_positions, "tail")
        if max(head_start, tail_start) < min(head_end, tail_end):
            raise ValueError(f"Overlapping head/tail role groups for relation: {relation}")
        transformed = list(description)
        replacements = [
            (head_start, head_end, ["[s]", "[HEAD]", "[/s]"]),
            (tail_start, tail_end, ["[o]", "[TAIL]", "[/o]"]),
        ]
        for (start, end, replacement) in sorted(replacements, reverse=True):
            transformed[start:end] = replacement
        return (relation_label, transformed[body_start:])

    def _encode_pair(self, query_words, context_words):
        return self.tokenizer(
            text=query_words,
            text_pair=context_words,
            is_split_into_words=True,
            padding="max_length",
            truncation="only_second",
            max_length=self.args.max_length,
            return_tensors="pt",
        )

    @staticmethod
    def _alignment(encoded):
        word_ids_raw = encoded.word_ids(batch_index=0)
        sequence_ids = encoded.sequence_ids(batch_index=0)
        word_ids = torch.tensor(
            [
                word_id if sequence_id == 1 and word_id is not None else -1
                for (word_id, sequence_id) in zip(word_ids_raw, sequence_ids)
            ],
            dtype=torch.long,
        )
        context_mask = word_ids.ge(0)
        word_start_mask = torch.zeros_like(context_mask)
        word_end_mask = torch.zeros_like(context_mask)
        previous_word = -1
        for (index, word_id) in enumerate(word_ids.tolist()):
            if word_id >= 0 and word_id != previous_word:
                word_start_mask[index] = True
            previous_word = word_id
        for (index, word_id) in enumerate(word_ids.tolist()):
            if word_id < 0:
                continue
            next_word = word_ids[index + 1].item() if index + 1 < len(word_ids) else -1
            if next_word != word_id:
                word_end_mask[index] = True
        return (word_ids_raw, sequence_ids, word_ids, context_mask, word_start_mask, word_end_mask)

    @staticmethod
    def _mark_boundary_labels(word_ids, word_start_mask, spans, side):
        labels = torch.zeros_like(word_ids, dtype=torch.bool)
        for (start, end) in spans:
            target = int(start) if side == "start" else int(end)
            labels.masked_fill_(word_start_mask & word_ids.eq(target), True)
        return labels

    def build_grid_feature(self, relation, context_words, gt_word_pairs, meta_info=None):
        query_words = self.relation_queries[relation].split()
        encoded = self._encode_pair(query_words, context_words)
        (
            word_ids_raw,
            sequence_ids,
            word_ids,
            context_mask,
            word_start_mask,
            word_end_mask,
        ) = self._alignment(encoded)
        seq_len = self.args.max_length
        rel_labels = torch.zeros((seq_len, seq_len), dtype=torch.bool)
        rel_tail_labels = torch.zeros((seq_len, seq_len), dtype=torch.bool)
        head_span_labels = torch.zeros((seq_len, seq_len), dtype=torch.bool)
        tail_span_labels = torch.zeros((seq_len, seq_len), dtype=torch.bool)
        max_gold_triplets = int(self.args.max_gold_triplets)
        gold_triplet_tokens = torch.full((max_gold_triplets, 4), -1, dtype=torch.long)
        gold_triplet_mask = torch.zeros(max_gold_triplets, dtype=torch.bool)
        head_spans = sorted({tuple(head) for (head, _) in gt_word_pairs})
        tail_spans = sorted({tuple(tail) for (_, tail) in gt_word_pairs})

        def map_word_span(start, end):
            (token_start, token_end) = (None, None)
            for (token_index, (word_id, sequence_id)) in enumerate(zip(word_ids_raw, sequence_ids)):
                if sequence_id != 1 or word_id is None:
                    continue
                if word_id == start and token_start is None:
                    token_start = token_index
                if word_id == end:
                    token_end = token_index
            if token_start is None or token_end is None:
                return None
            return (token_start, token_end)

        mapped_gold_triplets = []
        for (head_span, tail_span) in gt_word_pairs:
            head_tokens = map_word_span(*head_span)
            tail_tokens = map_word_span(*tail_span)
            if head_tokens is None or tail_tokens is None:
                continue
            rel_labels[head_tokens[0], tail_tokens[0]] = True
            rel_tail_labels[head_tokens[1], tail_tokens[1]] = True
            head_span_labels[head_tokens[0], head_tokens[1]] = True
            tail_span_labels[tail_tokens[0], tail_tokens[1]] = True
            mapped_gold_triplets.append((head_tokens[0], tail_tokens[0], head_tokens[1], tail_tokens[1]))
        for (gold_index, triplet) in enumerate(mapped_gold_triplets[:max_gold_triplets]):
            gold_triplet_tokens[gold_index] = torch.tensor(triplet)
            gold_triplet_mask[gold_index] = True
        meta = dict(meta_info or {})
        meta.update(
            {
                "word_ids": word_ids_raw,
                "sequence_ids": sequence_ids,
                "query_text": " ".join(query_words),
                "candidate_verification_parts": self.relation_candidate_verification_parts[relation],
                "context_tokens": context_words,
            }
        )

        def token_type_ids(item):
            return item.get("token_type_ids", torch.zeros((1, seq_len), dtype=torch.long))[0]

        return {
            "input_ids": encoded["input_ids"][0],
            "attention_mask": encoded["attention_mask"][0],
            "token_type_ids": token_type_ids(encoded),
            "context_mask": context_mask,
            "main_word_ids": word_ids,
            "word_start_mask": word_start_mask,
            "word_end_mask": word_end_mask,
            "head_start_labels": self._mark_boundary_labels(word_ids, word_start_mask, head_spans, "start"),
            "head_end_labels": self._mark_boundary_labels(word_ids, word_start_mask, head_spans, "end"),
            "tail_start_labels": self._mark_boundary_labels(word_ids, word_start_mask, tail_spans, "start"),
            "tail_end_labels": self._mark_boundary_labels(word_ids, word_start_mask, tail_spans, "end"),
            "rel_labels": rel_labels,
            "rel_tail_labels": rel_tail_labels,
            "head_span_labels": head_span_labels,
            "tail_span_labels": tail_span_labels,
            "gold_triplet_tokens": gold_triplet_tokens,
            "gold_triplet_mask": gold_triplet_mask,
            "meta": meta,
        }


class TrainDatasetGrid(BaseGridDataset):
    def __init__(self, args, tokenizer, raw_templates, data, hard_negative_map=None):
        super().__init__(args, tokenizer, raw_templates)
        self.features = []
        self.hard_negative_map = hard_negative_map or {}
        neg_k = max(int(args.negative_relations_per_sentence), 0)
        self.training_relations = sorted(
            {
                str(subject[-1]).strip()
                for item in data
                for subject in item.get("subject", [])
                if str(subject[-1]).strip() in self.relation_queries
            }
        )
        for (source_id, item) in enumerate(data):
            context_words = item["tokenized_text"]
            annotation_triplet_count = len(item.get("subject", []))
            relation_pairs = defaultdict(list)
            positive_relations = set()
            for (subject, obj) in zip(item.get("subject", []), item.get("object", [])):
                relation = str(subject[-1]).strip()
                positive_relations.add(relation)
                for head_span in subject[0]:
                    for tail_span in obj[0]:
                        relation_pairs[relation].append(
                            ((head_span[0], head_span[-1]), (tail_span[0], tail_span[-1]))
                        )
            gold_triplet_count = sum(
                (
                    len(set(pairs))
                    for (relation, pairs) in relation_pairs.items()
                    if relation in self.relation_queries
                )
            )
            sentence_meta = {
                "source_id": source_id,
                "is_single": annotation_triplet_count == 1,
                "annotation_triplet_count": annotation_triplet_count,
                "gold_triplet_count": gold_triplet_count,
            }
            for (relation, pairs) in relation_pairs.items():
                if relation in self.relation_queries:
                    self.features.append(
                        (
                            relation,
                            context_words,
                            pairs,
                            {
                                "rel": relation,
                                "query_has_gold_relation": True,
                                "query_gold_triplet_count": len(set(pairs)),
                                **sentence_meta,
                            },
                        )
                    )
            negative_pool = [
                relation for relation in self.training_relations if relation not in positive_relations
            ]
            if self.hard_negative_map and positive_relations:
                rank_maps = {
                    positive: {
                        relation: rank
                        for (rank, relation) in enumerate(self.hard_negative_map.get(positive, []))
                    }
                    for positive in positive_relations
                }
                fallback_rank = len(self.training_relations) + 1
                negative_pool.sort(
                    key=lambda relation: (
                        min((rank_map.get(relation, fallback_rank) for rank_map in rank_maps.values())),
                        relation,
                    )
                )
                hard_count = min(max(neg_k - 1, 1), len(negative_pool))
                hard_relations = negative_pool[:hard_count]
                remaining_relations = negative_pool[hard_count:]
                random.shuffle(remaining_relations)
                negative_pool = hard_relations + remaining_relations
            else:
                random.shuffle(negative_pool)
            for relation in negative_pool[: min(neg_k, len(negative_pool))]:
                self.features.append(
                    (
                        relation,
                        context_words,
                        [],
                        {
                            "rel": relation,
                            "query_has_gold_relation": False,
                            "query_gold_triplet_count": 0,
                            **sentence_meta,
                        },
                    )
                )
        self.source_to_indices = defaultdict(list)
        for (index, (_, _, _, meta)) in enumerate(self.features):
            self.source_to_indices[int(meta["source_id"])].append(index)

    def __getitem__(self, index):
        (relation, context_words, pairs, meta) = self.features[index]
        return self.build_grid_feature(relation, context_words, pairs, meta)

    def __len__(self):
        return len(self.features)


class SentenceGroupedBatchSampler(Sampler):
    """Keep every sampled relation query from a sentence in one minibatch.

    The Stage-2 final decoder compares candidates across relation queries, so
    shuffling individual queries would make a sentence-global training loss
    ill-defined. ``sentences_per_batch`` controls memory; the actual number of
    query rows is the sum of the selected sentence groups.
    """

    def __init__(self, dataset, sentences_per_batch, generator=None):
        self.groups = list(dataset.source_to_indices.values())
        self.sentences_per_batch = max(int(sentences_per_batch), 1)
        self.generator = generator

    def __iter__(self):
        order = torch.randperm(len(self.groups), generator=self.generator).tolist()
        for start in range(0, len(order), self.sentences_per_batch):
            indices = []
            for group_index in order[start : start + self.sentences_per_batch]:
                indices.extend(self.groups[group_index])
            if indices:
                yield indices

    def __len__(self):
        return (len(self.groups) + self.sentences_per_batch - 1) // self.sentences_per_batch


class EvalDatasetGrid(BaseGridDataset):
    def __init__(self, args, tokenizer, raw_templates, data, types):
        super().__init__(args, tokenizer, raw_templates)
        self.features = []
        for (sent_id, item) in enumerate(data):
            context_words = item["tokenized_text"]
            subjects = item.get("subject", [])
            objects = item.get("object", [])
            relation_pairs = defaultdict(list)
            gt_triplets = set()
            for (subject, obj) in zip(subjects, objects):
                relation = str(subject[-1]).strip()
                for head_span_raw in subject[0]:
                    for tail_span_raw in obj[0]:
                        head_span = (head_span_raw[0], head_span_raw[-1])
                        tail_span = (tail_span_raw[0], tail_span_raw[-1])
                        relation_pairs[relation].append((head_span, tail_span))
                        gt_triplets.add((relation, head_span, tail_span))
            for relation_type in types:
                relation = str(relation_type).strip()
                if relation not in self.relation_queries:
                    continue
                meta = {
                    "sent_id": sent_id,
                    "is_single": len(subjects) == 1,
                    "rel": relation,
                    "gt_triplets": gt_triplets,
                }
                self.features.append((relation, context_words, relation_pairs.get(relation, []), meta))
        self.source_to_indices = defaultdict(list)
        for (index, (_, _, _, meta)) in enumerate(self.features):
            self.source_to_indices[int(meta["sent_id"])].append(index)

    def __getitem__(self, index):
        (relation, context_words, pairs, meta) = self.features[index]
        return self.build_grid_feature(relation, context_words, pairs, meta)

    def __len__(self):
        return len(self.features)


class GridRelationCollator:
    def __init__(self, args, tokenizer):
        self.args = args
        self.tokenizer = tokenizer

    def __call__(self, batch):
        tensor_keys = [key for key in batch[0] if key != "meta"]
        output = {key: torch.stack([feature[key] for feature in batch]) for key in tensor_keys}
        output["meta"] = [feature["meta"] for feature in batch]
        return output
