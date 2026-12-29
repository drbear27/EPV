"""EPV paper protocol. Use run.py for the two phases in sequence."""
import json
import os
import random
from pathlib import Path
import numpy as np
import torch
from config import parse_args
from training import Trainer

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def set_seed(args):
    seed = args.random_seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = args.deterministic
    torch.backends.cudnn.benchmark = args.cudnn_benchmark and not args.deterministic
    torch.use_deterministic_algorithms(args.deterministic, warn_only=True)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = args.allow_tf32
        torch.backends.cudnn.allow_tf32 = args.allow_tf32
        torch.set_float32_matmul_precision("high")


def save(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf8")


def run_split(args, i):
    name = f"{args.dataset_name}_m{args.m}_{i}"
    args.dataset = str(args.dataset_root / name)
    args.split_id = i
    seed = args.random_seed
    root = args.output_root / "checkpoints"
    suffix = Path(name) / f"seed_{seed}"
    proposer = root / "proposer" / suffix / "best_model.pt"
    verifier = root / "verifier" / suffix / "joint_rank_decode.pt"
    fusion = root / "fusion" / suffix / "fusion.pt"
    thresholds = [root / "decoder" / suffix / f"epoch_{k}.pt" for k in range(1, 4)]
    target = proposer if args.phase == "stage1" else verifier
    if not args.eval_only and target.exists():
        raise FileExistsError(f"{target} exists. Use a fresh output directory or evaluation mode.")
    if args.phase == "stage1":
        if args.eval_only:
            if not proposer.is_file():
                raise FileNotFoundError(proposer)
            return
        args.negative_relations_per_sentence = 1
        args.output_dir = str(root / "proposer")
        set_seed(args)
        Trainer(args, seed).train(1.0, 1.0)
        return
    args.negative_relations_per_sentence = 3
    args.output_dir = str(root / "verifier")
    set_seed(args)
    trainer = Trainer(args, seed)
    trainer.load_checkpoint(str(proposer))
    # Initialize the verifier from the stage seed, independently of proposer setup.
    set_seed(args)
    trainer.g.manual_seed(seed)
    if args.eval_only:
        trainer.load_cross_encoder_verifier(str(verifier))
        trainer.load_global_score_calibrator(str(fusion))
        trainer.load_posthoc_calibrator(str(thresholds[-1]))
    else:
        trainer.train_cross_encoder_verifier_warmup()
        for module in (trainer.model, trainer.cross_verifier_encoder, trainer.cross_verifier_head):
            module.zero_grad(set_to_none=True)
        set_seed(args)
        trainer.g.manual_seed(seed)
        trainer.train_global_score_calibrator(str(fusion))
        # Reuse the frozen scores in memory and reset the decoder sampler.
        set_seed(args)
        trainer.g.manual_seed(seed)
        trainer.train_three_epochs(thresholds)
    scores = trainer.evaluate()
    return dict(
        dataset=name,
        split=i,
        test=dict(
            single_global_top1=scores["single_cross_top1_metrics"],
            dynamic_multi={k: scores["multi_" + k] for k in ("p", "r", "f1")},
        ),
    )


def main():
    args = parse_args()
    folder = (
        args.output_root
        / "results"
        / "final_zsrte"
        / f"{args.dataset_name}_m{args.m}"
        / f"seed_{args.random_seed}"
    )
    rows = []
    chosen = 0 if args.num_splits == 1 and args.split_id is None else args.split_id
    for i in range(args.num_splits) if chosen is None else [chosen]:
        row = run_split(args, i)
        if row:
            save(folder / f"split_{i}" / "metrics.json", row)
            rows.append(row)
    if rows:
        macro = {"single": sum(x["test"]["single_global_top1"]["f1"] for x in rows) / len(rows)}
        for k in ("p", "r", "f1"):
            macro["multi_" + k] = sum(x["test"]["dynamic_multi"][k] for x in rows) / len(rows)
        filename = f"split_{chosen}_run.json" if chosen is not None else "all_splits.json"
        save(folder / filename, dict(macro=macro, splits=rows))
        print(macro)


if __name__ == "__main__":
    main()
