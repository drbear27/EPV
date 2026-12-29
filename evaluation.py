"""EPV decoding. Single compares raw fused scores across queries.
Multi filters within each query before resolving exact directed-pair conflicts.
"""
from collections import defaultdict
from pathlib import Path
import json
import torch
from tqdm import tqdm
from modeling import candidate_spans_compete
from utils import EvalDatasetGrid


def decode_query(meta, tokens, valid, scores, relative, overlap, limit):
    words, sequences = meta["word_ids"], meta["sequence_ids"]
    single = meta["is_single"]
    order = scores if single else relative
    indices = valid.nonzero().flatten().tolist()
    indices.sort(key=lambda j: order[j].item(), reverse=True)
    accepted = []
    for j in indices:
        margin = relative[j].item()
        if not single and margin <= 0:
            continue
        sh, oh, st, ot = tokens[j].tolist()
        if any(k >= len(words) or sequences[k] != 1 or words[k] is None for k in (sh, oh, st, ot)):
            continue
        h, t = (words[sh], words[st]), (words[oh], words[ot])
        triple = (meta["rel"], h, t)
        if single:
            return [(scores[j].item(), triple)]
        if any(candidate_spans_compete(h, t, other[1], other[2], overlap) for _, other in accepted):
            continue
        accepted.append((torch.sigmoid(torch.tensor(margin)).item(), triple))
        if len(accepted) >= max(1, limit):
            break
    return accepted


def select(items, single):
    if single:
        return {max(items, key=lambda x: x[0])[1]} if items else set()
    groups = defaultdict(list)
    for score, triple in items:
        groups[triple[1:]].append((score, triple))
    return {min(group, key=lambda x: (-x[0], x[1][0]))[1] for group in groups.values()}


def metrics(gold, predicted, ids):
    correct = sum(len(gold[i] & predicted[i]) for i in ids)
    p = correct / max(1, sum(len(predicted[i]) for i in ids))
    r = correct / max(1, sum(len(gold[i]) for i in ids))
    f1 = 2 * p * r / (p + r) if p + r else 0
    return dict(
        p=p, r=r, f1=f1, exact=sum(predicted[i] == gold[i] for i in ids) / max(1, len(ids)), total=len(ids)
    )


class Evaluation:
    @torch.inference_mode()
    def evaluate(self, eval_type="test"):
        args = self.args
        folder = Path(args.dataset)
        rows = json.loads((folder / f"{eval_type}.json").read_bytes())
        labels = json.loads((folder / f"{eval_type}_labels.json").read_bytes())
        dataset = EvalDatasetGrid(args, self.tokenizer, self.raw_templates, rows, labels)
        for module in (
            self.model,
            self.cross_verifier_encoder,
            self.cross_verifier_head,
            self.cross_calibration_head,
        ):
            module.eval()
        gold, single, candidates = {}, {}, defaultdict(list)
        for x in tqdm(self._build_evaluation_loader(dataset), desc=eval_type):
            inputs = {
                k: v.to(args.device, non_blocking=args.pin_memory)
                for k, v in x.items()
                if not k.endswith("_labels") and k not in ("meta", "gold_triplet_tokens", "gold_triplet_mask")
            }
            with torch.amp.autocast(self.device_type, dtype=torch.float16, enabled=self.use_amp):
                result = self.model(**inputs)
            tokens = result.rerank_candidate_tokens
            mask = result.rerank_candidate_mask
            grid = result.rerank_candidate_scores.float()
            base, record = self._cross_verifier_scores(x["meta"], x["main_word_ids"], tokens, mask)
            mask = mask & record
            fused, _, _ = self._configured_cross_candidate_scores(grid, base.float(), mask)
            threshold = self._cross_calibration_threshold(fused, mask, 0.0)
            relative = (fused - threshold[:, None]).masked_fill(~mask, -1e4).float()
            cpu = [z.cpu() for z in (tokens, mask, fused, relative)]
            for m, tok, valid, score, margin in zip(x["meta"], *cpu):
                idx = m["sent_id"]
                gold[idx], single[idx] = set(m["gt_triplets"]), m["is_single"]
                candidates[idx].extend(
                    decode_query(
                        m,
                        tok,
                        valid,
                        score,
                        margin,
                        args.local_nms_overlap_threshold,
                        args.closed_loop_max_candidates,
                    )
                )
        predicted = {i: select(candidates[i], single[i]) for i in gold}
        one = metrics(gold, predicted, [i for i in gold if single[i]])
        many = metrics(gold, predicted, [i for i in gold if not single[i]])
        return dict(single_cross_top1_metrics=one, multi_p=many["p"], multi_r=many["r"], multi_f1=many["f1"])
