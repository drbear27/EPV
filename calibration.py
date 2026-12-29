"""EPV score calibration and threshold learning.

The proposer and the cross-encoder verifier stay frozen.
Four scalar parameters translate raw expert scores into validity logits; a
fifth scalar learns their globally shared convex mixture from candidate BCE.
"""
from __future__ import annotations
import math
import os
import random
from collections import defaultdict
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

POSTHOC_EPOCHS = 3
SCORE_MODE = "global_calibrated_convex_fusion"


def _inverse_softplus(value: float) -> float:
    value = max(float(value), 1e-08)
    return math.log(math.expm1(value)) if value < 20.0 else value


class GlobalCalibratedConvexHead(nn.Module):
    """Two monotone scalar calibrators followed by one convex gate."""

    def __init__(self, min_temperature: float = 0.001) -> None:
        super().__init__()
        self.min_temperature = float(min_temperature)
        self.grid_center = nn.Parameter(torch.tensor(0.0))
        self.base_center = nn.Parameter(torch.tensor(0.0))
        self.grid_temperature_raw = nn.Parameter(torch.tensor(0.0))
        self.base_temperature_raw = nn.Parameter(torch.tensor(0.0))
        self.fusion_logit = nn.Parameter(torch.tensor(0.0))

    def initialize_from_scores(
        self,
        grid_scores: torch.Tensor,
        base_scores: torch.Tensor,
        labels: torch.Tensor,
        initial_weight: float = 0.5,
    ) -> None:
        """Initialize centers between classes and temperatures from spread."""
        if grid_scores.numel() == 0 or base_scores.numel() == 0:
            raise ValueError("Cannot initialize calibration from empty scores.")
        labels = labels.bool()

        def center_and_temperature(scores: torch.Tensor):
            scores = scores.detach().float()
            if labels.any() and (~labels).any():
                center = 0.5 * (scores[labels].mean() + scores[~labels].mean())
            else:
                center = scores.mean()
            temperature = scores.std(unbiased=False).clamp_min(self.min_temperature * 10.0)
            return (center, temperature)

        (grid_center, grid_temperature) = center_and_temperature(grid_scores)
        (base_center, base_temperature) = center_and_temperature(base_scores)
        weight = min(max(float(initial_weight), 0.0001), 1.0 - 0.0001)
        with torch.no_grad():
            self.grid_center.copy_(grid_center)
            self.base_center.copy_(base_center)
            self.grid_temperature_raw.fill_(_inverse_softplus(float(grid_temperature) - self.min_temperature))
            self.base_temperature_raw.fill_(_inverse_softplus(float(base_temperature) - self.min_temperature))
            self.fusion_logit.fill_(math.log(weight / (1.0 - weight)))

    def temperatures(self):
        grid = F.softplus(self.grid_temperature_raw) + self.min_temperature
        base = F.softplus(self.base_temperature_raw) + self.min_temperature
        return (grid, base)

    def calibrated_scores(self, grid_scores: torch.Tensor, base_scores: torch.Tensor):
        (grid_temperature, base_temperature) = self.temperatures()
        calibrated_grid = (grid_scores.float() - self.grid_center) / grid_temperature
        calibrated_base = (base_scores.float() - self.base_center) / base_temperature
        return (calibrated_grid, calibrated_base)

    def fusion_weight(self) -> torch.Tensor:
        return torch.sigmoid(self.fusion_logit)

    def forward(self, grid_scores: torch.Tensor, base_scores: torch.Tensor):
        (calibrated_grid, calibrated_base) = self.calibrated_scores(grid_scores, base_scores)
        weight = self.fusion_weight()
        fused = (1.0 - weight) * calibrated_grid + weight * calibrated_base
        return (fused, calibrated_grid, calibrated_base)

    def summary(self) -> dict[str, float]:
        (grid_temperature, base_temperature) = self.temperatures()
        return {
            "grid_center": float(self.grid_center.detach().cpu()),
            "grid_temperature": float(grid_temperature.detach().cpu()),
            "base_center": float(self.base_center.detach().cpu()),
            "base_temperature": float(base_temperature.detach().cpu()),
            "fusion_weight": float(self.fusion_weight().detach().cpu()),
        }


class Calibration:
    """Fit monotone score calibration, convex fusion and a frozen-score decoder."""

    def _initialize_global_score_calibrator(self) -> None:
        if self.global_score_calibrator is not None:
            return
        self.global_score_calibrator = (
            GlobalCalibratedConvexHead(min_temperature=float(self.args.global_calibration_min_temperature))
            .float()
            .to(self.args.device)
        )

    def _freeze_experts(self) -> None:
        self.model.eval()
        self.cross_verifier_encoder.eval()
        self.cross_verifier_head.eval()
        for module in (self.model, self.cross_verifier_encoder, self.cross_verifier_head):
            for parameter in module.parameters():
                parameter.requires_grad_(False)

    def _collect_global_calibration_scores(self):
        """Run frozen experts once and retain the natural supervised pool."""
        if self._frozen_score_cache is not None:
            return self._frozen_score_cache
        if self.cross_verifier_encoder is None:
            raise RuntimeError("Load the frozen Stage-2 expert first.")
        self._freeze_experts()
        generator_state = self.g.get_state()
        python_random_state = random.getstate()
        posthoc_sentences_per_batch = int(self.args.joint_decode_sentences_per_batch)
        stage2_candidate_batch = int(self.args.cross_verifier_batch_size)
        self.args.joint_decode_sentences_per_batch = int(self.args.a3_collection_sentences_per_batch)
        self.args.cross_verifier_batch_size = int(self.args.a3_collection_candidate_batch_size)
        try:
            (loader, _) = self._training_loader()
        except Exception:
            self.args.cross_verifier_batch_size = stage2_candidate_batch
            raise
        finally:
            self.args.joint_decode_sentences_per_batch = posthoc_sentences_per_batch
            random.setstate(python_random_state)
        grid_chunks = []
        base_chunks = []
        label_chunks = []
        posthoc_records = []
        counters = defaultdict(int)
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
        try:
            pbar = tqdm(
                loader,
                desc=f"Collecting training scores (sent_batch={self.args.a3_collection_sentences_per_batch}, candidate_batch={self.args.cross_verifier_batch_size})",
            )
            for batch in pbar:
                proposal_inputs = {
                    key: value.to(self.args.device, non_blocking=bool(self.args.pin_memory))
                    for (key, value) in batch.items()
                    if key not in proposal_excluded
                }
                with torch.inference_mode(), torch.amp.autocast(
                    self.device_type, dtype=torch.float16, enabled=self.use_amp
                ):
                    proposals = self.model(**proposal_inputs)
                    (base_scores, record_mask) = self._cross_verifier_scores(
                        batch["meta"],
                        batch["main_word_ids"],
                        proposals.rerank_candidate_tokens,
                        proposals.rerank_candidate_mask,
                    )
                    valid_mask = proposals.rerank_candidate_mask & record_mask
                    labels = proposals.rerank_candidate_labels & valid_mask
                    supervision = self._query_supervision_masks(labels, valid_mask, batch["meta"])
                    supervised = supervision["supervised_candidate_mask"]
                    keep = valid_mask & supervised
                if keep.any():
                    grid_chunks.append(proposals.rerank_candidate_scores.float()[keep].cpu())
                    base_chunks.append(base_scores.float()[keep].cpu())
                    label_chunks.append(labels[keep].float().cpu())
                for (row, item) in enumerate(batch["meta"]):
                    candidate_indices = valid_mask[row].nonzero(as_tuple=False).flatten()
                    if candidate_indices.numel() == 0:
                        continue
                    posthoc_records.append(
                        {
                            "meta": dict(item),
                            "grid": proposals.rerank_candidate_scores[row, candidate_indices]
                            .detach()
                            .float()
                            .cpu(),
                            "base": base_scores[row, candidate_indices].detach().float().cpu(),
                            "labels": labels[row, candidate_indices].detach().bool().cpu(),
                        }
                    )
                counters["candidates"] += int(keep.sum().item())
                counters["positives"] += int(labels[keep].sum().item())
                pbar.set_postfix(candidates=counters["candidates"], positives=counters["positives"])
        finally:
            self.g.set_state(generator_state)
            self.args.cross_verifier_batch_size = stage2_candidate_batch
        if not grid_chunks:
            raise RuntimeError("No supervised natural candidates were collected.")
        cache = dict(
            grid=torch.cat(grid_chunks),
            base=torch.cat(base_chunks),
            labels=torch.cat(label_chunks),
            posthoc_records=posthoc_records,
        )
        self._frozen_score_cache = cache
        return cache

    @staticmethod
    def _binary_nll(logits: torch.Tensor, labels: torch.Tensor):
        return F.binary_cross_entropy_with_logits(logits, labels)

    def train_global_score_calibrator(self, checkpoint_path: str) -> None:
        self._initialize_global_score_calibrator()
        cache = self._collect_global_calibration_scores()
        grid_cpu = cache["grid"]
        base_cpu = cache["base"]
        labels_cpu = cache["labels"]
        head = self.global_score_calibrator
        assert head is not None
        head.initialize_from_scores(
            grid_cpu, base_cpu, labels_cpu, initial_weight=float(self.args.global_fusion_initial_weight)
        )
        dataset = TensorDataset(grid_cpu, base_cpu, labels_cpu)
        calibration_generator = torch.Generator()
        calibration_generator.manual_seed(int(self.args.random_seed) + 31073)
        loader = DataLoader(
            dataset,
            batch_size=int(self.args.global_calibration_batch_size),
            shuffle=True,
            generator=calibration_generator,
            num_workers=0,
            pin_memory=bool(self.args.pin_memory),
        )
        for parameter in head.parameters():
            parameter.requires_grad_(True)
        head.fusion_logit.requires_grad_(False)
        expert_optimizer = torch.optim.Adam(
            [head.grid_center, head.base_center, head.grid_temperature_raw, head.base_temperature_raw],
            lr=float(self.args.global_calibration_lr),
        )
        for epoch in range(int(self.args.global_calibration_epochs)):
            running = 0.0
            steps = 0
            for (grid, base, labels) in loader:
                grid = grid.to(self.args.device, non_blocking=True)
                base = base.to(self.args.device, non_blocking=True)
                labels = labels.to(self.args.device, non_blocking=True)
                expert_optimizer.zero_grad(set_to_none=True)
                (calibrated_grid, calibrated_base) = head.calibrated_scores(grid, base)
                loss = self._binary_nll(calibrated_grid, labels) + self._binary_nll(calibrated_base, labels)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite global expert-calibration loss.")
                loss.backward()
                expert_optimizer.step()
                running += float(loss.detach().item())
                steps += 1
        for parameter in head.parameters():
            parameter.requires_grad_(False)
        head.fusion_logit.requires_grad_(True)
        fusion_optimizer = torch.optim.Adam([head.fusion_logit], lr=float(self.args.global_fusion_lr))
        for epoch in range(int(self.args.global_fusion_epochs)):
            running = 0.0
            steps = 0
            for (grid, base, labels) in loader:
                grid = grid.to(self.args.device, non_blocking=True)
                base = base.to(self.args.device, non_blocking=True)
                labels = labels.to(self.args.device, non_blocking=True)
                fusion_optimizer.zero_grad(set_to_none=True)
                (fused, _, _) = head(grid, base)
                loss = self._binary_nll(fused, labels)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite global convex-fusion loss.")
                loss.backward()
                fusion_optimizer.step()
                running += float(loss.detach().item())
                steps += 1
        for parameter in head.parameters():
            parameter.requires_grad_(False)
        head.eval()
        self.args.cross_calibration_alpha = float(head.fusion_weight().detach().cpu())
        checkpoint = {
            "global_calibrated_convex_v1": True,
            "state_dict": head.state_dict(),
            "min_temperature": float(head.min_temperature),
            "summary": head.summary(),
        }
        os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        torch.save(checkpoint, checkpoint_path)

    def load_global_score_calibrator(self, checkpoint_path: str) -> None:
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(f"Global calibration checkpoint is missing: {checkpoint_path}")
        try:
            state = torch.load(checkpoint_path, map_location=self.args.device, weights_only=True)
        except TypeError:
            state = torch.load(checkpoint_path, map_location=self.args.device)
        if not bool(state.get("global_calibrated_convex_v1", False)):
            raise RuntimeError("Unsupported global calibration checkpoint.")
        checkpoint_temperature = float(state.get("min_temperature", 0.001))
        if not math.isclose(
            checkpoint_temperature,
            float(self.args.global_calibration_min_temperature),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise RuntimeError(
                f"Global calibration min-temperature mismatch: {checkpoint_temperature} != {self.args.global_calibration_min_temperature}."
            )
        self._initialize_global_score_calibrator()
        assert self.global_score_calibrator is not None
        self.global_score_calibrator.load_state_dict(state["state_dict"])
        self.global_score_calibrator.eval()
        for parameter in self.global_score_calibrator.parameters():
            parameter.requires_grad_(False)
        self.args.cross_calibration_alpha = float(self.global_score_calibrator.fusion_weight().detach().cpu())

    def _configured_cross_candidate_scores(self, grid_scores, base_scores, valid_mask, meta=None):
        del meta
        if self.global_score_calibrator is None:
            raise RuntimeError("Load or train Global Calibration before score composition.")
        (fused, calibrated_grid, calibrated_base) = self.global_score_calibrator(grid_scores, base_scores)
        valid_mask = valid_mask.bool()
        calibrated_grid = calibrated_grid.masked_fill(~valid_mask, 0.0)
        calibrated_base = calibrated_base.masked_fill(~valid_mask, 0.0)
        fused = fused.masked_fill(~valid_mask, -10000.0)
        self._latest_diagnostic_grid_scores = calibrated_grid.detach()
        scale = torch.ones(grid_scores.size(0), dtype=grid_scores.dtype, device=grid_scores.device)
        return (fused, calibrated_base, scale)

    def _initialize_cross_calibration_head(self):
        if self.cross_calibration_head is not None:
            return
        self.cross_calibration_head = (
            nn.Sequential(
                nn.LayerNorm(6),
                nn.Linear(6, int(self.args.cross_calibration_hidden_size)),
                nn.GELU(),
                nn.Dropout(float(self.args.cross_calibration_dropout)),
                nn.Linear(int(self.args.cross_calibration_hidden_size), 1),
            )
            .float()
            .to(self.args.device)
        )

    @staticmethod
    def _cross_calibration_features(candidate_scores, candidate_mask):
        candidate_mask = candidate_mask.bool()
        count = candidate_mask.sum(dim=1).float()
        safe_count = count.clamp_min(1.0)
        masked_scores = candidate_scores.masked_fill(~candidate_mask, -10000.0)
        top2 = torch.topk(masked_scores, k=2, dim=1).values
        top1_score = top2[:, 0]
        top2_score = torch.where(count.ge(2), top2[:, 1], top1_score)
        score_sum = candidate_scores.masked_fill(~candidate_mask, 0.0).sum(dim=1)
        score_mean = score_sum / safe_count
        variance = ((candidate_scores - score_mean.unsqueeze(1)).square() * candidate_mask).sum(
            dim=1
        ) / safe_count
        score_std = variance.clamp_min(0.0).sqrt()
        top1_score = torch.where(count.gt(0), top1_score, torch.zeros_like(top1_score))
        top2_score = torch.where(count.gt(0), top2_score, torch.zeros_like(top2_score))
        return torch.stack(
            [top1_score, top2_score, top1_score - top2_score, score_mean, score_std, count.log1p()], dim=-1
        )

    def _cross_calibration_threshold(self, candidate_scores, candidate_mask, threshold_offset=0.0):
        if self.cross_calibration_head is None:
            return None
        feature_scores = candidate_scores
        feature_scores = feature_scores.detach()
        features = self._cross_calibration_features(feature_scores, candidate_mask)
        threshold = self.cross_calibration_head(features).squeeze(-1)
        return threshold + float(threshold_offset) * features[:, 4]

    def _cross_calibration_loss(self, scores, threshold, labels, valid_mask, query_has_gold_relation=None):
        valid_mask = valid_mask.bool()
        positive_mask = valid_mask & labels.bool()
        positive_queries = positive_mask.any(dim=1)
        if query_has_gold_relation is None:
            active_queries = valid_mask.any(dim=1)
        else:
            active_queries = positive_queries | ~query_has_gold_relation.bool()
            active_queries &= valid_mask.any(dim=1)
        active_valid = valid_mask & active_queries.unsqueeze(1)
        positive_mask = active_valid & labels.bool()
        negative_mask = active_valid & ~positive_mask
        threshold = threshold.unsqueeze(1)
        positive_queries = positive_mask.any(dim=1)
        if positive_queries.any():
            positive_loss = (
                F.softplus(threshold - scores + float(self.args.cross_calibration_positive_margin))
                * positive_mask
            )
            positive_loss = positive_loss.sum(dim=1) / positive_mask.sum(dim=1).clamp_min(1)
            positive_loss = positive_loss[positive_queries].mean()
        else:
            positive_loss = threshold.sum() * 0.0
        negative_queries = negative_mask.any(dim=1)
        if negative_queries.any():
            negative_loss = self._negative_topk_softplus(
                scores - threshold + float(self.args.cross_calibration_negative_margin), negative_mask
            )
            negative_loss = negative_loss[negative_queries].mean()
        else:
            negative_loss = threshold.sum() * 0.0
        return positive_loss + float(self.args.cross_calibration_negative_weight) * negative_loss

    def _cached_posthoc_batches(self, cache):
        """Rebatch cached frozen scores with the original sentence sampler."""
        grouped = defaultdict(list)
        for record in cache["posthoc_records"]:
            grouped[int(record["meta"]["source_id"])].append(record)
        source_ids = sorted(grouped)
        order = torch.randperm(len(source_ids), generator=self.g).tolist()
        sentences_per_batch = max(int(self.args.joint_decode_sentences_per_batch), 1)
        for start in range(0, len(order), sentences_per_batch):
            records = []
            for group_index in order[start : start + sentences_per_batch]:
                records.extend(grouped[source_ids[group_index]])
            if not records:
                continue
            width = max((int(record["grid"].numel()) for record in records))
            rows = len(records)
            grid = torch.zeros(rows, width, dtype=torch.float32)
            base = torch.zeros(rows, width, dtype=torch.float32)
            labels = torch.zeros(rows, width, dtype=torch.bool)
            valid = torch.zeros(rows, width, dtype=torch.bool)
            meta = []
            for (row, record) in enumerate(records):
                count = int(record["grid"].numel())
                grid[row, :count] = record["grid"].float()
                base[row, :count] = record["base"].float()
                labels[row, :count] = record["labels"].bool()
                valid[row, :count] = True
                meta.append(record["meta"])
            yield {
                "grid_scores": grid,
                "base_scores": base,
                "labels": labels,
                "valid_mask": valid,
                "meta": meta,
            }

    def _cached_posthoc_batch_count(self, cache):
        sentence_count = len({int(record["meta"]["source_id"]) for record in cache["posthoc_records"]})
        size = max(int(self.args.joint_decode_sentences_per_batch), 1)
        return (sentence_count + size - 1) // size

    def load_posthoc_calibrator(self, checkpoint_path):
        state = torch.load(checkpoint_path, map_location=self.args.device, weights_only=True)
        if (
            state["score_mode"] != "global_calibrated_convex_fusion"
            or state["calibration_feature_mode"] != "normalized6"
        ):
            raise ValueError("Expected a fused EPV threshold checkpoint")
        self._initialize_cross_calibration_head()
        self.cross_calibration_head.load_state_dict(state["cross_calibration_head"])
        self.cross_calibration_head.float().eval()
        for parameter in self.cross_calibration_head.parameters():
            parameter.requires_grad_(False)

    def _checkpoint_payload(self, trained_epochs):
        return dict(
            cross_calibration_head=self.cross_calibration_head.state_dict(),
            trained_epochs=trained_epochs,
            score_mode="global_calibrated_convex_fusion",
            calibration_feature_mode="normalized6",
        )

    def train_three_epochs(self, checkpoint_paths):
        self._initialize_cross_calibration_head()
        self.model.eval()
        self.cross_verifier_encoder.eval()
        self.cross_verifier_head.eval()
        self.global_score_calibrator.eval()
        for module in (
            self.model,
            self.cross_verifier_encoder,
            self.cross_verifier_head,
            self.global_score_calibrator,
        ):
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        for parameter in self.cross_calibration_head.parameters():
            parameter.requires_grad_(True)
        optimizer = torch.optim.AdamW(
            self.cross_calibration_head.parameters(),
            lr=float(self.args.posthoc_lr),
            weight_decay=float(self.args.others_weight_decay),
        )
        cache = self._frozen_score_cache
        for (epoch_index, checkpoint_path) in enumerate(checkpoint_paths, start=1):
            self.cross_calibration_head.train()
            running = defaultdict(float)
            pbar = tqdm(
                self._cached_posthoc_batches(cache),
                total=self._cached_posthoc_batch_count(cache),
                desc=f"Sfused Posthoc Threshold+Count {epoch_index}/{POSTHOC_EPOCHS}",
            )
            for (step, batch) in enumerate(pbar, start=1):
                optimizer.zero_grad(set_to_none=True)
                meta = batch["meta"]
                grid_scores = batch["grid_scores"].to(self.args.device, non_blocking=True)
                base_scores = batch["base_scores"].to(self.args.device, non_blocking=True)
                valid_mask = batch["valid_mask"].to(self.args.device, non_blocking=True)
                labels = batch["labels"].to(self.args.device, non_blocking=True) & valid_mask
                with torch.no_grad():
                    (final_scores, _, _) = self._configured_cross_candidate_scores(
                        grid_scores, base_scores, valid_mask, meta=meta
                    )
                final_scores = final_scores.detach().clone()
                supervision = self._query_supervision_masks(labels, valid_mask, meta)
                supervised_mask = supervision["supervised_candidate_mask"]
                thresholds = self._cross_calibration_threshold(final_scores, valid_mask)
                threshold_loss = self._cross_calibration_loss(
                    final_scores,
                    thresholds,
                    labels,
                    supervised_mask,
                    query_has_gold_relation=supervision["relation_present"],
                )
                count_loss = self._sentence_count_loss(
                    final_scores, thresholds, labels, supervised_mask, meta
                )
                loss = (
                    float(self.args.posthoc_threshold_weight) * threshold_loss
                    + float(self.args.posthoc_count_weight) * count_loss
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite Sfused post-hoc loss detected.")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.cross_calibration_head.parameters(), float(self.args.max_grad_norm)
                )
                optimizer.step()
                values = {
                    "loss": float(loss.detach().item()),
                    "threshold": float(threshold_loss.detach().item()),
                    "count": float(count_loss.detach().item()),
                }
                for (name, value) in values.items():
                    running[name] = value if step == 1 else 0.9 * running[name] + 0.1 * value
                pbar.set_postfix(
                    loss=f"{running['loss']:.4f}",
                    th=f"{running['threshold']:.4f}",
                    cnt=f"{running['count']:.4f}",
                )
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self._checkpoint_payload(epoch_index), checkpoint_path)
