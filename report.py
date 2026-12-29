"""Check the five-split reports against Table 2. No model loading."""
import argparse
import json
from pathlib import Path
from statistics import mean

KEYS = ("single", "multi_p", "multi_r", "multi_f1")


def summarize(report, setting):
    rows = report["splits"]
    if len(rows) != 5 or {r["dataset"] for r in rows} != {f"{setting}_{i}" for i in range(5)}:
        raise ValueError(f"{setting}: expected splits 0 through 4")
    values = []
    for row in rows:
        test = row["test"]
        multi = test["dynamic_multi"]
        values.append([test["single_global_top1"]["f1"], multi["p"], multi["r"], multi["f1"]])
    scores = [mean(column) for column in zip(*values)]
    if not all(abs(report["macro"][k] - v) < 1e-8 for k, v in zip(KEYS, scores)):
        raise ValueError(f"{setting}: inconsistent macro scores")
    return [f"{v * 100:.2f}" for v in scores]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "outputs")
    p.add_argument("--all", action="store_true", help="Require all six settings")
    args = p.parse_args()
    ref = json.loads(Path(__file__).with_name("table2.json").read_text())
    found = 0
    print("setting         Single   Multi-P Multi-R Multi-F1   vs. paper (pp)")
    for setting, expected in ref.items():
        path = args.output / "results/final_zsrte" / setting / "seed_42/all_splits.json"
        if not path.exists() and not args.all:
            continue
        results = summarize(json.loads(path.read_text(encoding="utf8")), setting)
        delta = [f"{float(a)-b:+.2f}" for a, b in zip(results, expected)]
        print(f"{setting:16}" + "".join(f"{s:8}" for s in results), " ".join(delta))
        found += 1
    if not found:
        p.error("No complete seed-42 reports found. Run all five splits of a setting first.")


if __name__ == "__main__":
    main()
