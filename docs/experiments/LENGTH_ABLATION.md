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
| Varied setting | `max_length` only (128 vs 256); seeds 42–46 |

Training runs never touch the deployed model: `train_transformer.py --out DIR --no-deploy`
writes everything into its own directory, and `collect_ablation.py` copies the results into
`artifacts/`. Every configuration is evaluated on the test split, not only the configuration
that happened to win on validation.

```bash
for seed in 42 43 44 45 46; do
  .venv/bin/python train_transformer.py --model .cache/distilbert-base-uncased \
    --lengths 128 256 --epochs 2 --batch-size 32 --threads 6 --bf16 --seed $seed \
    --out .cache/exp/seed-$seed --no-deploy
done
.venv/bin/python collect_ablation.py --run .cache/exp/seed-42 \
  --extra-run .cache/exp/seed-43 .cache/exp/seed-44 .cache/exp/seed-45 .cache/exp/seed-46
```

## Validation-set results

| Seed | 128 tokens F1 | 256 tokens F1 | Delta (pt) | 128 train (s) | 256 train (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 97.43% | 97.76% | +0.33 | 207 | 469 |
| 43 | 97.42% | 97.20% | −0.23 | 241 | 419 |
| 44 | 97.25% | 97.80% | +0.55 | 230 | 457 |
| 45 | 97.49% | 97.77% | +0.28 | 210 | 406 |
| 46 | 97.10% | 97.09% | −0.01 | 203 | 406 |
| **mean ± sd** | **97.34% ± 0.16** | **97.52% ± 0.35** | **+0.18 ± 0.30** | 218 | 431 |

Paired t-test on the five per-seed deltas: t = 1.35, **p = 0.25**. On the validation split the
two lengths are **not reliably different**: one seed has no change and one is negative, and the
run-to-run spread of the 256-token model is twice that of the 128-token model.

Truncation rate on the validation split: 72.1% at 128 tokens, 49.3% at 256 tokens.

## Test-set results

Every configuration is evaluated on the test split, so the rows are not restricted to the
configuration that won on validation.

| Seed | 128 tokens F1 | 256 tokens F1 | Delta (pt) |
| ---: | ---: | ---: | ---: |
| 42 | 97.07% | 98.17% | +1.10 |
| 43 | 97.05% | 97.64% | +0.59 |
| 44 | 97.37% | 97.77% | +0.40 |
| 45 | 97.08% | 97.46% | +0.38 |
| 46 | 97.32% | 98.22% | +0.90 |
| **mean ± sd** | **97.18% ± 0.15** | **97.85% ± 0.33** | **+0.67 ± 0.32** |

Paired t-test: t = 4.75, **p = 0.009**. All five seeds favour 256 tokens, by 0.4 to 1.1 points.

**The two splits disagree**, and the report should say so rather than pick the friendlier one:
the same models are significantly better with 256 tokens on the test split but not on the
validation split. The most likely explanation is split-level sampling noise — the 128-token
model scores 97.34% on validation but 97.18% on test, so the two subsets are not equally
difficult. With five seeds and one fixed split this cannot be resolved; a repeated-split study
(three independent 5/1/1 splits) is the decisive experiment and is listed as future work.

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
| DistilBERT, 256 tokens, seed 42 | 98.17% | [97.52, 98.76] | 33 |
| DistilBERT, 256 tokens, seed 46 | 98.22% | — | — |

Across the five 256-token seeds the mean test F1 is 97.85%, still nominally below the SVM's
98.05%, but the best runs are above it. McNemar between the SVM and the seed-42 256-token
model: 20 emails right only for the SVM, 22 right only for DistilBERT, **p = 0.88** — a
statistical tie. The original one-point gap between SVM and DistilBERT was therefore mostly an
input-length artefact; the honest statement is "the two models are on the same level, with the
remaining difference smaller than the seed-to-seed spread".

## Cost

Training the 256-token model takes about 2.0× as long on the same machine (≈431 s vs ≈218 s
per run) and inference is slower as well because the sequence is longer. That cost buys about
+0.7 points of test F1 and removes half of the truncation, which is worth stating explicitly
in the report instead of assuming the transformer is simply "worse".

## Limitations

- Five seeds, one fixed split, two epochs, one machine, bf16 training.
- Validation F1 is noisier for 256 tokens (sd 0.35 vs 0.16), so single-run comparisons of the
  two lengths can easily point the wrong way.
- Validation and test disagree on significance; repeated splits would settle it.
- Longer training or a different epoch budget may move both rows; the ablation isolates the
  input length only under the fixed 2-epoch budget.
- The 256-token model is not deployed; `artifacts/distilbert`, `results.json` and the main
  dashboard table still describe the 128-token model.

Machine-readable results: `artifacts/length_ablation.json` (validation rows of the primary
run), `artifacts/length_ablation_seeds.json` (validation, mean and sd over seeds),
`artifacts/length_ablation_test.json` (test, mean and sd over seeds) and
`artifacts/length_256_test_predictions.csv` (seed-42 256-token test predictions).

`artifacts/transformer-run/history-128.json` and `history-256.json` are the training curves
of the seed-42 runs behind this table, which is why the 128 curve differs slightly from the
original 128-token training run shipped with the repository. The deployed model, its
`transformer_config.json` and the numbers in `results.json` are unchanged.
