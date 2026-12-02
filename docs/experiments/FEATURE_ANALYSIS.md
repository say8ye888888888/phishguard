# TF-IDF feature comparison

This validation-set comparison uses the saved group-isolated split: 12,265 training emails and 2,439 validation emails. The Logistic Regression and Linear SVM regularization values remain at their main-experiment choices, `C=2` and `C=1`. Both TF-IDF settings retain `min_df=2`, `max_df=0.98`, `max_features=80,000`, and sublinear term frequency. Only `ngram_range` changes from `(1, 1)` to `(1, 2)`. The test split is not used to select a feature setting.

| Classifier | Unigram-only validation phishing F1 | Unigram + bigram validation phishing F1 | Difference (percentage points) | Fitted feature counts |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 96.89% | 96.99% | +0.10 | 57,303 vs. 80,000 |
| Linear SVM | 97.55% | 97.92% | +0.37 | 57,303 vs. 80,000 |

The main models' saved validation F1 scores were reproduced exactly before this comparison. Under these fixed settings and this one validation split, unigram + bigram yields a small F1 increase for both classifiers. The 80,000-feature cap means the fitted vocabularies differ in content as well as size; this is a comparison of the two practical TF-IDF configurations, not an isolated estimate of every bigram's effect. No significance test or second split was performed.

The dashboard also shows the largest positive and negative linear coefficients for both representations. Positive coefficients favor the phishing class and negative coefficients favor the safe class within that fitted model. For example, `enron` has a strong negative coefficient in the saved main models, which is a warning that source-specific vocabulary may affect this dataset. Coefficients are not calibrated probabilities or causal explanations of individual predictions.

Reproduce the comparison with `python feature_analysis.py`. The machine-readable result is `artifacts/feature_analysis.json`.
