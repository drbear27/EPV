"""Proposer training and shared data loaders for EPV."""
import json
import os
import random
import numpy as np
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
from modeling import RelationExtractorGrid
from utils import TrainDatasetGrid, GridRelationCollator, SentenceGroupedBatchSampler

from calibration import Calibration
from verification import Verification
from evaluation import Evaluation

SPECIAL_TOKEN_SEEDS = {
    "[h]": "subject entity role",
    "[/h]": "end of subject entity role",
    "[t]": "object entity role",
    "[/t]": "end of object entity role",
    "[R]": "relation type",
    "[/R]": "end of relation type",
    "[s]": "subject entity left boundary",
    "[/s]": "subject entity right boundary",
    "[o]": "object entity left boundary",
    "[/o]": "object entity right boundary",
    "[HEAD]": "subject entity placeholder",
    "[TAIL]": "object entity placeholder",
}


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class Trainer(Verification, Calibration, Evaluation):
    def __init__(self, args, seed):
        self.args = args
        self.seed = seed

        self.tokenizer = AutoTokenizer.from_pretrained(
            args.encoder_name, use_fast=True, clean_up_tokenization_spaces=False
        )
        special_tokens_dict = {"additional_special_tokens": list(SPECIAL_TOKEN_SEEDS)}
        self.tokenizer.add_special_tokens(special_tokens_dict)
        self.args.h_token_id = self.tokenizer.convert_tokens_to_ids("[h]")
        self.args.h_end_token_id = self.tokenizer.convert_tokens_to_ids("[/h]")
        self.args.t_token_id = self.tokenizer.convert_tokens_to_ids("[t]")
        self.args.t_end_token_id = self.tokenizer.convert_tokens_to_ids("[/t]")
        self.args.r_token_id = self.tokenizer.convert_tokens_to_ids("[R]")
        self.args.r_end_token_id = self.tokenizer.convert_tokens_to_ids("[/R]")
        self.args.s_token_id = self.tokenizer.convert_tokens_to_ids("[s]")
        self.args.s_end_token_id = self.tokenizer.convert_tokens_to_ids("[/s]")
        self.args.o_token_id = self.tokenizer.convert_tokens_to_ids("[o]")
        self.args.o_end_token_id = self.tokenizer.convert_tokens_to_ids("[/o]")
        self.args.head_placeholder_token_id = self.tokenizer.convert_tokens_to_ids("[HEAD]")
        self.args.tail_placeholder_token_id = self.tokenizer.convert_tokens_to_ids("[TAIL]")
        self.model = RelationExtractorGrid(args)
        self.model.encoder.resize_token_embeddings(len(self.tokenizer))
        self._initialize_special_token_embeddings()
        self.model = self.model.float().to(args.device)
        self.device_type = torch.device(args.device).type
        self.use_amp = bool(args.amp) and self.device_type == "cuda"
        with open(self.args.prompts, "r", encoding="utf-8") as f:
            self.raw_templates = json.load(f)
        self.collator = GridRelationCollator(self.args, self.tokenizer)
        self.g = torch.Generator()
        self.g.manual_seed(self.seed)
        self.cross_verifier_tokenizer = None
        self.cross_verifier_encoder = None
        self.cross_verifier_head = None
        self.cross_verifier_marker_ids = {}

        self.cross_calibration_head = None
        self.global_score_calibrator = None
        self._frozen_score_cache = None

    def load_checkpoint(self, checkpoint_path):
        state = torch.load(checkpoint_path, map_location=self.args.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.float().eval()

    def _build_evaluation_loader(self, eval_dataset):
        """Hook for score providers that require sentence-complete batches."""
        return DataLoader(
            eval_dataset,
            batch_size=self.args.eval_batch_size,
            shuffle=False,
            collate_fn=self.collator,
            **self._loader_performance_kwargs(),
        )

    def _loader_performance_kwargs(self):
        workers = max(int(self.args.num_workers), 0)
        kwargs = {"num_workers": workers, "pin_memory": bool(self.args.pin_memory)}
        if workers > 0:
            kwargs.update(
                {"persistent_workers": True, "prefetch_factor": max(int(self.args.prefetch_factor), 1)}
            )
        return kwargs

    def _initialize_special_token_embeddings(self):
        embeddings = self.model.encoder.get_input_embeddings().weight

        with torch.no_grad():
            for (marker, seed_phrase) in SPECIAL_TOKEN_SEEDS.items():
                marker_id = self.tokenizer.convert_tokens_to_ids(marker)
                seed_ids = self.tokenizer(seed_phrase, add_special_tokens=False)["input_ids"]
                if not seed_ids:
                    raise ValueError(f"Cannot tokenize semantic seed phrase for {marker}: {seed_phrase}")
                seed_tensor = torch.tensor(seed_ids, device=embeddings.device)
                seed_embeddings = embeddings.index_select(0, seed_tensor)
                semantic_mean = seed_embeddings.mean(dim=0)
                target_norm = seed_embeddings.norm(dim=-1).mean()
                semantic_mean = semantic_mean * (target_norm / semantic_mean.norm().clamp_min(1e-12))
                embeddings[marker_id].copy_(semantic_mean)

    def train(self, stage1_sgrid_query_rank_weight=0.0, stage1_sgrid_sentence_rank_weight=0.0):
        train_data_dir = os.path.join(self.args.dataset, "train.json")
        with open(train_data_dir, "r", encoding="utf-8") as f:
            raw_train_data = json.load(f)
        no_decay = ["bias", "LayerNorm.weight"]
        for (name, parameter) in self.model.named_parameters():
            if name.startswith(("null_head.", "verifier_span_encoder.", "candidate_verifier.")):
                parameter.requires_grad_(False)
        encoder_params = list(self.model.encoder.named_parameters())
        span_params = [
            (n, p)
            for (n, p) in self.model.named_parameters()
            if n.startswith("head_span_bif") or n.startswith("tail_span_bif")
        ]

        other_params = [
            (n, p)
            for (n, p) in self.model.named_parameters()
            if "encoder" not in n
            and (not n.startswith("null_head"))
            and (not n.startswith("verifier_span_encoder"))
            and (not n.startswith("candidate_verifier"))
            and (not n.startswith("head_span_bif"))
            and (not n.startswith("tail_span_bif"))
        ]
        optimizer_grouped_parameters = []
        for parameters, lr, decay in (
            (encoder_params, self.args.encoder_lr, self.args.encoder_weight_decay),
            (other_params, self.args.others_lr, self.args.others_weight_decay),
            (span_params, self.args.entity_span_lr, self.args.others_weight_decay),
        ):
            for exempt in (False, True):
                group = [v for k, v in parameters if any(part in k for part in no_decay) == exempt]
                optimizer_grouped_parameters.append(
                    dict(params=group, lr=lr, weight_decay=0.0 if exempt else decay)
                )
        optimizer = torch.optim.AdamW(optimizer_grouped_parameters)
        fp16_params = [
            n for (n, p) in self.model.named_parameters() if p.requires_grad and p.dtype == torch.float16
        ]
        if fp16_params:
            self.model.float()
        train_data = TrainDatasetGrid(self.args, self.tokenizer, self.raw_templates, raw_train_data)
        train_loader = DataLoader(
            train_data,
            batch_sampler=SentenceGroupedBatchSampler(
                train_data, self.args.joint_decode_sentences_per_batch, generator=self.g
            ),
            collate_fn=self.collator,
            worker_init_fn=seed_worker,
            generator=self.g,
            **self._loader_performance_kwargs(),
        )
        steps_per_epoch = len(train_loader)
        scheduler_total_epochs = max(int(self.args.scheduler_total_epochs), int(self.args.num_epochs))
        num_steps = scheduler_total_epochs * steps_per_epoch
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, int(num_steps * self.args.warmup_ratio), num_steps
        )
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        dataset_m_name = os.path.basename(os.path.normpath(self.args.dataset))
        save_dir = os.path.join(self.args.output_dir, dataset_m_name, f"seed_{self.seed}")
        os.makedirs(save_dir, exist_ok=True)
        for epoch in range(self.args.num_epochs):
            self.model.train()
            pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{self.args.num_epochs}")
            running_loss = 0.0
            batch_count = 0
            for x in pbar:
                batch_count += 1
                optimizer.zero_grad(set_to_none=True)
                model_inputs = {
                    key: value.to(self.args.device, non_blocking=bool(self.args.pin_memory))
                    for (key, value) in x.items()
                    if key != "meta"
                }
                with torch.amp.autocast(self.device_type, dtype=torch.float16, enabled=self.use_amp):
                    outputs = self.model(**model_inputs)
                    loss = outputs.loss
                    (sgrid_rank_loss, sgrid_rank_parts) = self._stage1_sgrid_rank_loss(
                        outputs.rerank_candidate_scores,
                        outputs.rerank_candidate_labels,
                        outputs.rerank_candidate_mask,
                        x["meta"],
                        stage1_sgrid_query_rank_weight,
                        stage1_sgrid_sentence_rank_weight,
                    )
                    loss = loss + sgrid_rank_loss
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                log_every = max(int(self.args.log_every), 1)
                if batch_count == 1 or batch_count % log_every == 0:
                    current_loss = loss.detach().float().item()
                    running_loss = (
                        current_loss if running_loss == 0 else 0.9 * running_loss + 0.1 * current_loss
                    )
                    pbar.set_postfix(loss=running_loss)
            checkpoint_path = os.path.join(save_dir, "best_model.pt")
            torch.save(self.model.state_dict(), checkpoint_path)
            self.model.float().eval()

    def _training_loader(self):
        train_path = os.path.join(self.args.dataset, "train.json")
        with open(train_path, "r", encoding="utf-8") as handle:
            raw_train_data = json.load(handle)
        training_relations = sorted(
            {str(subject[-1]).strip() for item in raw_train_data for subject in item.get("subject", [])}
        )
        hard_negative_map = None
        hard_negative_map = self._semantic_hard_negative_map(training_relations)
        dataset = TrainDatasetGrid(
            self.args, self.tokenizer, self.raw_templates, raw_train_data, hard_negative_map=hard_negative_map
        )
        sampler = SentenceGroupedBatchSampler(
            dataset, int(self.args.joint_decode_sentences_per_batch), generator=self.g
        )
        loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            collate_fn=self.collator,
            worker_init_fn=seed_worker,
            generator=self.g,
            **self._loader_performance_kwargs(),
        )
        return (loader, len(training_relations))
