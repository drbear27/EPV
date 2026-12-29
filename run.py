"""Run the EPV paper protocol. Each phase starts in a fresh process."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["fewrel", "wikizsl"], required=True)
    p.add_argument("--m", type=int, choices=[5, 10, 15], required=True)
    p.add_argument("--split", type=int, choices=range(5))
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--output", type=Path, default=ROOT / "outputs")
    p.add_argument("--proposer", default="google-bert/bert-base-uncased")
    p.add_argument("--verifier", default="microsoft/deberta-v3-base")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate file layout and print commands without loading models",
    )
    args = p.parse_args()
    data = args.data / args.dataset
    for i in range(5) if args.split is None else [args.split]:
        split = data / "splits" / f"{args.dataset}_m{args.m}_{i}"
        for f in [
            data / "relations.json",
            *(
                split / name
                for name in ("train.json", "dev.json", "test.json", "dev_labels.json", "test_labels.json")
            ),
        ]:
            if not f.is_file():
                p.error(f"Missing {f}. Run prepare_data.py first.")
    common = [
        "--dataset_name",
        args.dataset,
        "--m",
        str(args.m),
        "--dataset_root",
        str(data / "splits"),
        "--prompts",
        str(data / "relations.json"),
        "--stage1_encoder",
        args.proposer,
        "--stage2_encoder",
        args.verifier,
        "--output_root",
        str(args.output),
        "--device",
        args.device,
    ]
    if args.split is not None:
        common += ["--split_id", str(args.split), "--num_splits", "1"]
    if args.eval_only:
        common.append("--eval_only")
    for phase in ("stage1", "stage2"):
        cmd = [sys.executable, str(ROOT / "main.py"), "--phase", phase, *common]
        print(subprocess.list2cmdline(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
