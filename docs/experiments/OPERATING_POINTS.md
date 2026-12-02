# Calibration and operating points

The dashboard reports phishing F1 at the default decision threshold. That is not how a
phishing filter is deployed: operators pick a false-positive budget first and then accept the
recall they get. This analysis answers that question.

## Method

1. Platt scaling (a one-dimensional logistic regression on the decision score) is fitted on the
   validation split. DistilBERT's softmax probability is logit-transformed before scaling.
2. For each target false-positive rate (0.5%, 1%, 2%) the smallest calibrated threshold whose
   **validation** FPR stays within the target is selected. The smallest admissible threshold
   keeps the most recall.
3. The test split is only used to report the resulting recall, precision and realised FPR.

No test label is used for fitting or for choosing a threshold.

```bash
.venv/bin/python calibration.py                 # targets 0.5% 1% 2%
.venv/bin/python calibration.py --targets 0.002 0.005 0.01
```

## Calibration quality

| Model | Raw scores are probabilities? | Brier (calibrated) | ECE (calibrated) | Brier (raw) | ECE (raw) |
| --- | --- | ---: | ---: | ---: | ---: |
| Logistic Regression | no, margin | 0.0130 | 0.80% | — | — |
| Linear SVM | no, margin | 0.0103 | 0.69% | — | — |
| DistilBERT | yes, softmax | 0.0165 | 1.31% | 0.0170 | 1.43% |

After Platt scaling all three produce probabilities that are close to calibrated on the test
split: the largest expected calibration error is 1.3%, and the reliability curves follow the
diagonal. DistilBERT's softmax was already close, so calibration changes it little.

## Operating points on the fixed test split

| Model | Target FPR | Threshold chosen on validation | Test recall | Test precision | Test F1 | Realised FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.5% | 0.948 | 89.60% | 99.75% | 94.40% | 0.13% |
| | 1% | 0.656 | 97.76% | 97.87% | 97.82% | 1.21% |
| | 2% | 0.407 | 98.99% | 96.20% | 97.57% | 2.23% |
| Linear SVM | 0.5% | 0.906 | 94.63% | 99.41% | 96.96% | 0.32% |
| | 1% | 0.655 | 98.21% | 98.10% | 98.16% | 1.08% |
| | 2% | 0.370 | 99.11% | 96.72% | 97.90% | 1.91% |
| DistilBERT (128 tokens) | 0.5% | 0.964 | **94.97%** | 98.95% | 96.92% | 0.57% |
| | 1% | 0.778 | 97.43% | 96.78% | 97.10% | 1.84% |
| | 2% | 0.216 | 98.99% | 95.16% | 97.04% | 2.86% |

For reference, at the default threshold of 0.5 the calibrated models give F1 97.67% (LR),
98.11% (SVM) and 97.07% (DistilBERT), which matches the uncalibrated results in
`results.json`.

## What this changes

- **At the default threshold the SVM still wins on F1.** Calibration does not reorder the
  models there.
- **At a strict false-positive budget the ranking changes.** With FPR ≤ 0.5% the 128-token
  DistilBERT keeps 94.97% recall, slightly ahead of the SVM (94.63%) and well ahead of
  logistic regression (89.60%). Logistic regression degrades fastest when the threshold is
  pushed towards high precision.
- **The result is consistent with the length ablation.** A transformer that reads more of the
  email keeps more phishing emails at the same false-positive budget; the F1 gap at 0.5 is
  not the whole story.

## Limitations

- The validation split contains 1,501 negatives, so a 0.5% target corresponds to about 7.5
  emails. The threshold is therefore coarse and the realised test FPR moves by tenths of a
  point (DistilBERT overshoots its 1% target at 1.84%).
- One fixed split and one Platt fit; no cross-validation of the calibration.
- The 256-token model was not calibrated here; it is not the deployed model.
- A real deployment would also pay for label delay and drift, which this offline analysis
  cannot represent.

Machine-readable results: `artifacts/calibration.json` (Platt coefficients, ECE/Brier,
reliability curves and every operating point).
