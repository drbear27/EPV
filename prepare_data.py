"""Prepare selected continuous splits from a local BoG checkout."""
import argparse
import hashlib
import json
from pathlib import Path

from preparation import fewrel, wikizsl

ROOT = Path(__file__).resolve().parent
HASHES = json.loads((ROOT / "preparation/sha256.json").read_text(encoding="utf8"))
DATASETS = {"fewrel": ("FewRel", fewrel), "wikizsl": ("Wiki-ZSL", wikizsl)}


def checked_copy(source, key, target):
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != HASHES[key]:
        raise ValueError(f"Unexpected file: {source}. Check the BoG commit and disable Git CRLF conversion.")
    if target.exists():
        if target.read_bytes() != data:
            raise FileExistsError(f"Refusing to overwrite different data: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(data)


def prepare(source, output, dataset, counts, splits):
    folder, builder = DATASETS[dataset]
    dest = output / dataset
    prompts = f"Prompts/{dataset}_prompts.json"
    raw = dest / "prompts.json"
    checked_copy(source / prompts, prompts, raw)
    for m in counts:
        for i in splits:
            name = f"{dataset}_m{m}_{i}"
            for filename in ("train.json", "dev.json", "test.json", "dev_labels.json", "test_labels.json"):
                key = f"Datasets/{folder}/{name}/{filename}"
                checked_copy(source / key, key, dest / "splits" / name / filename)
    target = dest / "relations.json"
    expected = HASHES[f"processed/{dataset}.json"]
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() != expected:
        raise FileExistsError(f"Refusing to overwrite different prompts: {target}")
    builder.rebuild(target, raw, dest / "splits")
    if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Generated descriptions differ for {dataset}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bog", required=True, type=Path)
    p.add_argument("--output", type=Path, default=ROOT / "data")
    p.add_argument("--dataset", choices=DATASETS, nargs="+", default=list(DATASETS))
    p.add_argument("--m", choices=(5, 10, 15), type=int, nargs="+", default=[5, 10, 15])
    p.add_argument("--split", choices=range(5), type=int, nargs="+", default=list(range(5)))
    args = p.parse_args()
    for dataset in args.dataset:
        prepare(args.bog, args.output, dataset, args.m, args.split)
