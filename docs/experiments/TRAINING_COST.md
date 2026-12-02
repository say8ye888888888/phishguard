# Training and tuning cost

`training_cost.py` separates the cost of the final model from the cost of choosing it, on
one machine. It refits LR and SVM in memory and writes only `artifacts/training_cost.json`;
the saved models, `results.json` and `predictions.csv` are not touched. Every refit
reproduces the saved validation F1 for all three values of C, and the refit selected
models give the same decision scores as the saved `.joblib` files (max difference 2e-11).

```bash
.venv/bin/python training_cost.py --repeats 3 --threads 6
# DistilBERT rows come from a --no-deploy run on the same machine:
.venv/bin/python train_transformer.py --model .cache/distilbert-base-uncased \
  --lengths 128 256 --epochs 2 --batch-size 32 --threads 6 --seed 42 \
  --out .cache/exp/cost-intel --no-deploy
.venv/bin/python training_cost.py --skip-linear --transformer-run .cache/exp/cost-intel
```

## Setup

| Item | Linear models | DistilBERT |
| --- | --- | --- |
| Machine | Intel Core i5-14600KF, 20 logical CPUs, Linux | same |
| Threads | 6 (threadpoolctl limit) | 6 (`torch.set_num_threads`) |
| Precision | float64 (scikit-learn default) | fp32 (no `--bf16`) |
| Software | Python 3.12.3, scikit-learn 1.4.2 | PyTorch 2.6.0+cpu, Transformers 4.46.3 |
| Repeats | median of 3 per stage | 1 run, seed 42 |
| Data | 12,265 training and 2,439 validation emails of the saved split | same |

## Stages included

| Model | Final model | Selection (search) |
| --- | --- | --- |
| LR, SVM | TF-IDF `fit_transform` on training + classifier fit, for the selected C | the same two stages for every C in {0.5, 1, 2}, plus TF-IDF transform and prediction on validation for each C. `train.py` refits the vectoriser for every C, so it is counted three times |
| DistilBERT | `Trainer.train()` wall time for 2 epochs, including the per-epoch validation pass and checkpoint saving | no hyperparameter search; the only selection is the best of the two epoch checkpoints, already inside the training time |

Model loading, CSV reading and test-set scoring are excluded everywhere.

## Linear models

| Model | C | Validation F1 | TF-IDF fit (s) | Classifier fit (s) | Validation scoring (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| LR | 0.5 | 96.09% | 4.31 | 0.26 | 0.42 |
| LR | 1 | 96.82% | 4.38 | 0.37 | 0.42 |
| LR | **2** | **96.99%** | 4.33 | 0.28 | 0.42 |
| SVM | 0.5 | 97.81% | 4.31 | 0.08 | 0.42 |
| SVM | **1** | **97.92%** | 4.32 | 0.10 | 0.42 |
| SVM | 2 | 97.92% | 4.29 | 0.13 | 0.41 |

| Model | Final model (s) | Whole C search (s) | Search / final |
| --- | ---: | ---: | ---: |
| LR (C=2) | 4.61 | 15.20 | 3.3× |
| SVM (C=1) | 4.41 | 14.48 | 3.3× |

TF-IDF vectorisation takes 94–98% of each linear fit. The classifier itself trains in
0.1–0.4 s. Vectorising once and reusing the matrix for all three C values would cut the
search to about 6 s; the deployed pipeline does not do this.

## DistilBERT

| max_length | Training incl. validation (s) | Validation passes (s) | Training excl. validation (s) | Validation F1 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 1,367 | 73 (36.2 + 36.5) | 1,294 | 97.37% |
| 256 | 3,018 | 158 (79.9 + 77.9) | 2,860 | 98.18% |

The 128-token run reproduces the shipped model's setup (seed 42, 2 epochs, batch 32) on
this machine; its validation F1 (97.37%) differs slightly from the shipped model (97.31%)
because the shipped model was trained on another CPU in another precision. The 256-token run
takes 2.2× as long as the 128-token run on this machine (2.0× in the bf16 ablation on the Apple
machine); its test F1 in this run is 98.11%, inside the five-seed range of the ablation.

## Comparison

| Model | Final model (s) | Incl. selection (s) | Relative to SVM final |
| --- | ---: | ---: | ---: |
| SVM | 4.4 | 14.5 | 1× |
| LR | 4.6 | 15.2 | 1.0× |
| DistilBERT-128 | 1,367 | 1,367 | 310× |
| DistilBERT-256 | 3,018 | 3,018 | 680× |

The optional length ablation adds its own cost on top: five seeds × two lengths, recorded
on an Apple M5 Pro in bf16, total 3,248 s (128 tokens: 218 s mean; 256 tokens: 431 s mean).

## Inference on the same machine

`inference_cost.py` repeats the `benchmark.py` protocol (raw text to label, batch 32, one warm-up
batch, median of 3 passes over the 2,466 test emails, model loading excluded, every pass must
reproduce the saved test predictions) on the i5-14600KF with 6 threads, and adds DistilBERT-256
(the seed-42 `--no-deploy` run above). It writes `artifacts/benchmark_intel.json`;
`artifacts/benchmark.json` (Apple machine) is unchanged.

```bash
.venv/bin/python inference_cost.py
```

| Model | ms / email | Relative to SVM |
| --- | ---: | ---: |
| LR | 0.171 | 1.0× |
| Linear SVM | 0.172 | 1× |
| DistilBERT-128 | 16.4 | 96× |
| DistilBERT-256 | 34.7 | 202× |

The same run saves both DistilBERT models' validation predictions
(`artifacts/distilbert_validation_predictions.csv`, validation F1 97.26% and 98.18%), which
`cascade_analysis.py` uses to choose the routing band on validation.

## Earlier measurements on other machines

| Source | Machine | What was timed | Value |
| --- | --- | --- | --- |
| `results.json` (`tuning_seconds`) | AMD CPU (Windows) | LR C search incl. validation | 29.7 s |
| `results.json` (`tuning_seconds`) | AMD CPU (Windows) | SVM C search incl. validation | 30.8 s |
| `results.json` (`training_seconds`) | AMD CPU (Windows), fp32, 6 threads | DistilBERT-128, 2 epochs | 1,801 s |
| `LENGTH_ABLATION.md` | Apple M5 Pro, bf16, 6 threads | DistilBERT 128 / 256, mean of 5 seeds | 218 s / 431 s |

The ratios agree across machines (search ≈ 3× a final linear fit; 256 tokens ≈ 2× 128
tokens), but absolute times differ by up to 6×. Only numbers from the same machine should
be compared directly.

## Limitations

- One repeat for DistilBERT; the linear medians come from three repeats.
- `benchmark.json` (used by the dashboard) was measured on the Apple machine; the report uses
  `benchmark_intel.json` so that training and inference come from one machine.
- No GPU measurements.
