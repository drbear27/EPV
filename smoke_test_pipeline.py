"""Offline CPU integration test using synthetic data and tiny random encoders."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.environ.update(HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
from transformers import set_seed, BertConfig, BertModel, BertTokenizerFast

ROOT = Path(__file__).resolve().parent


def main():
    set_seed(42)
    with tempfile.TemporaryDirectory() as temp:
        base = Path(temp)
        model = base / "encoder"
        model.mkdir()
        tokens = "[PAD] [UNK] [CLS] [SEP] [MASK] alice bob carol dave sees knows visits helps likes person is a relation where .".split()
        vocab = model / "vocab.txt"
        vocab.write_text("\n".join(tokens) + "\n", encoding="utf8")
        BertTokenizerFast(vocab_file=str(vocab)).save_pretrained(model)
        BertModel(
            BertConfig(
                vocab_size=len(tokens),
                hidden_size=32,
                num_hidden_layers=2,
                num_attention_heads=4,
                intermediate_size=64,
            )
        ).save_pretrained(model)
        split = base / "fewrel_m5_0"
        split.mkdir()
        labels = ["sees", "knows", "visits", "helps", "likes"]

        def dump(path, obj):
            path.write_text(json.dumps(obj), encoding="utf8")

        prompts = base / "relations.json"
        dump(
            prompts,
            [
                dict(
                    relation=r,
                    description=[r, "is", "a", "relation", "where", "person", r, "person", "."],
                    h=["person"],
                    t=["person"],
                    head_pos=[5],
                    tail_pos=[7],
                )
                for r in labels
            ],
        )
        samples = []
        for r in labels:
            for multi in (False, True):
                samples.append(
                    dict(
                        tokenized_text=["alice", r, "bob", "carol", r, "dave", "."],
                        subject=[[[[i, i]], r] for i in ([0, 3] if multi else [0])],
                        object=[[[[i, i]], r] for i in ([2, 5] if multi else [2])],
                    )
                )
        for part in ("train", "dev", "test"):
            dump(split / (part + ".json"), samples)
            if part != "train":
                dump(split / (part + "_labels.json"), labels)
        args = [
            sys.executable,
            str(ROOT / "main.py"),
            "--dataset_root",
            str(base),
            "--prompts",
            str(prompts),
            "--m",
            "5",
            "--split_id",
            "0",
            "--num_splits",
            "1",
            "--stage1_encoder",
            str(model),
            "--stage2_encoder",
            str(model),
            "--device",
            "cpu",
            "--num_workers",
            "0",
            "--output_root",
            str(base / "outputs"),
        ]
        for flags in (["--phase", "stage1"], ["--phase", "stage2"], ["--phase", "stage2", "--eval_only"]):
            subprocess.run(args + flags, cwd=base, check=True)
        result = base / "outputs/results/final_zsrte/fewrel_m5/seed_42/split_0_run.json"
        assert set(json.loads(result.read_text())["macro"]) == {"single", "multi_f1", "multi_p", "multi_r"}
        print("[PASS] synthetic pipeline and checkpoint reload")


if __name__ == "__main__":
    main()
