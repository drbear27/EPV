# EPV

Official implementation of **From Proposals to Decisions: Candidate-Conditioned Verification with Structural Evidence for Zero-Shot Relation Triplet Extraction**.

EPV proposes triplets by scoring entity spans and links. It then asks a question about each candidate and combines the verifier’s score with the original structural score to select the final triplets.

## Requirements

We used Python 3.10, PyTorch 2.3.0 and CUDA 12.1. Install the PyTorch 2.3.0 build for your system, then run the following command from the repository root.

```bash
python -m pip install -r requirements.txt
```

## Datasets

We use the FewRel and Wiki-ZSL splits from [BoG](https://github.com/LyuKaiLun/BoG) and adapt its prompt templates to generate relation descriptions and entity roles. The following commands prepare all 30 splits. Keep the original line endings for data validation.

```bash
git clone -c core.autocrlf=false https://github.com/LyuKaiLun/BoG.git ../BoG
git -C ../BoG checkout d795a9f1f3308d0934003df81cd04165ba408515
python prepare_data.py --bog ../BoG
```

## Training and Evaluation

Train and evaluate EPV on the first FewRel split with 10 unseen relations. The example uses a separate output directory so it can coexist with the five-split runs.

```bash
python run.py --dataset fewrel --m 10 --split 0 --output outputs/example
```

Evaluate the saved checkpoints for that split.

```bash
python run.py --dataset fewrel --m 10 --split 0 --output outputs/example --eval-only
```

To run all five Wiki-ZSL splits with 5 unseen relations, omit `--split`.

```bash
python run.py --dataset wikizsl --m 5
```

| Option | Description |
|---|---|
| `--dataset` | `fewrel` or `wikizsl` |
| `--m` | Number of unseen relations (5, 10 or 15) |
| `--split` | Split index (0–4). Omit for all five splits. |
| `--device` | Compute device (default `cuda:0`) |
| `--eval-only` | Evaluate existing checkpoints in the training output directory. |

By default, EPV loads [BERT](https://huggingface.co/google-bert/bert-base-uncased) and [DeBERTa-v3](https://huggingface.co/microsoft/deberta-v3-base). For local models, pass `--proposer PATH --verifier PATH`. Use a fresh `--output PATH` when retraining the same setting.

## Results

Table 2 reports percentages averaged over five splits. Single uses F1 for the top prediction per sentence. Multi uses micro-averaged precision, recall and F1 within each split.

| Dataset | Unseen relations | Single | Multi P | Multi R | Multi F1 |
|---|---:|---:|---:|---:|---:|
| FewRel | 5 | 56.01 | 50.62 | 62.80 | 56.00 |
| FewRel | 10 | 52.98 | 48.36 | 61.11 | 53.59 |
| FewRel | 15 | 50.00 | 41.85 | 51.19 | 45.23 |
| Wiki-ZSL | 5 | 53.19 | 63.72 | 61.52 | 62.30 |
| Wiki-ZSL | 10 | 43.49 | 54.74 | 61.94 | 57.88 |
| Wiki-ZSL | 15 | 39.95 | 42.37 | 45.55 | 43.41 |

To reproduce the table, run each dataset with `--m` set to 5, 10 and 15, omitting `--split` each time. If you ran the Wiki-ZSL example above, only five settings remain. Once all six `all_splits.json` reports are available, compare them with the paper using the same output directory as training.

```bash
python report.py --all
```

## Acknowledgments

We thank the authors of [RelationPrompt](https://github.com/declare-lab/RelationPrompt) and [Re-Cent](https://github.com/lizehan1999/Re-Cent) for the evaluation protocol and the authors of [BoG](https://github.com/LyuKaiLun/BoG) for the dataset splits and prompt templates.
