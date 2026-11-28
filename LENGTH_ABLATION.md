# Input-length ablation (128 vs 256 tokens)

The deployed DistilBERT model reads at most 128 tokens, so 72.1% of validation emails and
72.1% of test emails are truncated. This experiment re-trains the same model with
`max_length=256` and holds every other choice fixed, to separate "the transformer is weaker
than TF-IDF" from "the transformer sees two-thirds less text".

## Setup

| Item | Value |
| --- | --- |
| Data split | the saved group-isolated split in `artifacts/split.csv` (12,265 / 2,439 / 2,466) |
| Base model | `distilbert/distilbert-base-uncased`, revision pinned by `download_pretrained.py` |
| Hyperparameters | 2 epochs, batch 32, learning rate 2e-5, weight decay 0.01, AdamW |
| Precision / threads | bf16, 6 CPU threads, PyTorch 2.6.0 |
| Machine | Apple M5 Pro, CPU only |
| Varied setting | `max_length` only (128 vs 256); seeds 42, 43, 44 |

Training runs never touch the deployed model: `train_transformer.py --out DIR --no-deploy`
writes everything into its own directory, and `collect_ablation.py` copies the results into
`artifacts/`. Every configuration is evaluated on the test split, not only the configuration
that happened to win on validation.

```bash
for seed in 42 43 44; do
  .venv/bin/python train_transformer.py --model .cache/distilbert-base-uncased \
    --lengths 128 256 --epochs 2 --batch-size 32 --threads 6 --bf16 --seed $seed \
    --out .cache/exp/seed-$seed --no-deploy
done
.venv/bin/python collect_ablation.py --run .cache/exp/seed-42 \
  --extra-run .cache/exp/seed-43 .cache/exp/seed-44
```

## Validation-set results

| Seed | 128 tokens F1 | 256 tokens F1 | Delta (pt) | 128 train (s) | 256 train (s) | Truncated at 128 | Truncated at 256 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 97.43% | 97.76% | +0.33 | 207 | 469 | 72.1% | 49.3% |
| 43 | 97.42% | 97.20% | −0.23 | 241 | 419 | 72.1% | 49.3% |
| 44 | 97.25% | 97.80% | +0.55 | 230 | 457 | 72.1% | 49.3% |
| **mean ± sd** | **97.37% ± 0.10** | **97.58% ± 0.34** | **+0.22 ± 0.39** | 226 | 448 | | |

On the validation split the two lengths are **not reliably different**: the per-seed delta
changes sign, and the run-to-run spread of the 256-token model (0.34 pt) is larger than the
average difference (0.22 pt).

## Test-set results

| Seed | 128 tokens F1 | 256 tokens F1 | Delta (pt) |
| ---: | ---: | ---: | ---: |
| 42 | 97.07% | 98.17% | +1.10 |
| 43 | 97.05% | 97.64% | +0.59 |
| 44 | 97.37% | 97.77% | +0.40 |
| **mean ± sd** | **97.17% ± 0.18** | **97.86% ± 0.28** | **+0.69 ± 0.36** |

All three seeds favour 256 tokens on the test split. With three paired observations the
paired t-test gives p ≈ 0.08, so the direction is consistent but the sample is too small to
call the difference significant; the honest summary is "256 tokens is probably better on
unseen data, by roughly 0.4–1.1 points".

## Where the gain comes from

Test errors of the seed-42 pair, grouped by email length (token counts from the DistilBERT
tokenizer):

| Email length | Emails | 128 errors | 256 errors | McNemar p |
| --- | ---: | ---: | ---: | ---: |
| ≤ 128 tokens | 689 | 15 (2.18%) | 11 (1.60%) | 0.125 |
| 129–256 tokens | 598 | 6 (1.00%) | 4 (0.67%) | 0.625 |
| > 256 tokens | 1,179 | 32 (2.71%) | 18 (1.53%) | **0.001** |

The improvement is concentrated in the emails that the 128-token model cannot read in full.
Short emails — where neither model truncates — are unchanged within noise. That is the
mechanism the ablation was meant to test.

## Comparison with the linear SVM

| Model | Test F1 | 95% CI | Errors |
| --- | ---: | ---: | ---: |
| Linear SVM | 98.05% | [97.39, 98.64] | 35 |
| DistilBERT, 128 tokens (deployed) | 97.06% | [96.29, 97.85] | 53 |
| DistilBERT, 256 tokens (seed 42) | 98.17% | [97.52, 98.76] | 33 |

McNemar between the SVM and the 256-token model: 20 emails right only for the SVM, 22 right
only for DistilBERT, **p = 0.88** — a statistical tie. The earlier one-point gap between the
SVM and DistilBERT is therefore largely an input-length artefact rather than an advantage of
the linear model.

## Cost

Training the 256-token model takes roughly 2.0–2.2× as long as the 128-token model on the
same machine (≈450 s vs ≈225 s per run), and inference is slower as well because the
sequence is longer. On this data that cost buys about +0.7 points of test F1 and removes
half of the truncation — a trade-off worth stating explicitly in the report rather than
assuming the transformer is simply "worse".

## Limitations

- Three seeds, one fixed split, two epochs, one machine, bf16 training.
- Validation F1 is noisier for 256 tokens (sd 0.34 vs 0.10), so single-run comparisons of
  the two lengths can easily point the wrong way.
- Longer training or a different epoch budget may move both rows; the ablation isolates the
  input length only under the fixed 2-epoch budget.
- The 256-token model is not deployed; `artifacts/distilbert` and `artifacts/results.json`
  still describe the 128-token model shown in the dashboard's main table.

Machine-readable results: `artifacts/length_ablation.json` (validation rows of the primary
run), `artifacts/length_ablation_seeds.json` (validation, mean and sd over seeds),
`artifacts/length_ablation_test.json` (test, mean and sd over seeds) and
`artifacts/length_256_test_predictions.csv` (seed-42 256-token test predictions).

`artifacts/transformer-run/history-128.json` and `history-256.json` are the training curves
of the seed-42 runs behind this table, which is why the 128 curve differs slightly from the
original 128-token training run shipped with the repository. The deployed model, its
`transformer_config.json` and the numbers in `results.json` are unchanged.
