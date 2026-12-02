# Error analysis on the fixed test split

The saved test split contains 2,466 emails. At least one of the three models is wrong on 80 emails: 46 are missed by exactly one model, 20 by exactly two, and 14 by all three. These are descriptive results from the saved predictions, not a new model-selection experiment.

| Exact wrong-model combination | Emails |
| --- | ---: |
| Logistic Regression only | 7 |
| Linear SVM only | 4 |
| DistilBERT only | 35 |
| Logistic Regression + Linear SVM | 16 |
| Logistic Regression + DistilBERT | 3 |
| Linear SVM + DistilBERT | 1 |
| All three | 14 |

The rule-based features in `error_analysis.py` can overlap. For example, 1,777 of 2,466 test emails exceed DistilBERT's 128-token limit. At least one model is wrong on 57 of these 1,777 emails (3.2%), compared with 23 of 689 untruncated emails (3.3%). DistilBERT itself is wrong on 38 of 1,777 (2.1%) versus 15 of 689 (2.2%). This comparison does not show a higher observed error rate for truncated emails in this test split. It also cannot rule out truncation as a factor in individual cases.

## Four-example manual review

For a reproducible small review, the first email in `predictions.csv` was selected from each of four groups: all-model false positives, all-model false negatives, DistilBERT-only false positives, and DistilBERT-only false negatives. This is a 4-of-80 sample, not a complete manual audit. The complete review of all 80 errors is in [MANUAL_REVIEW.md](MANUAL_REVIEW.md).

| Sample ID | Saved label / wrong models | Text observation |
| --- | --- | --- |
| `2029d14df8c84751` | Safe / all three | Long forwarded lifestyle content, without an obvious account or credential request in the inspected text. The dataset label should be retained for scoring, while the example merits a label-quality discussion. |
| `036cebdc683a4370` | Phishing / all three | An 18-token request for an agent's address reads like an ordinary message in isolation. The phishing label is not evident from this short text alone. |
| `b296f1091847455d` | Safe / DistilBERT | A message about mobile devices includes a website and mailing-list footer. The link and length are observable features, not demonstrated reasons for the model's prediction. |
| `c3122b49c790e95d` | Phishing / DistilBERT | Long promotional text with quoted formatting exceeds 128 tokens. A 256-token experiment would be needed to test whether additional retained content changes this prediction. |

The public dataset's phishing label may also contain general spam. Reviewers should not treat these text observations or keyword flags as explanations of model decisions. Any final-report claim about label quality or why a model erred needs more manual evidence.
