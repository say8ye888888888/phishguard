# Data audit: cleaning, near duplicates, labels and lengths

This audit checks the saved split in `artifacts/split.csv` without changing it. `data_audit.py`
recounts the cleaning steps of `train.py`, samples near-duplicate groups and label examples with a
fixed seed (7607), searches for near duplicates that the MinHash grouping missed across the
train/test boundary, and tabulates email length by class and split. The manual judgements are
stored row by row in `artifacts/audit_review.csv`; `data_audit.json` holds the counts.

```bash
.venv/bin/python data_audit.py   # writes artifacts/data_audit.json and artifacts/audit_samples.csv
```

## Cleaning counts

| Step | Rows |
| --- | ---: |
| Downloaded records | 18,650 |
| Missing email text | −16 |
| Outside 10–200,000 characters | −542 |
| Normalized duplicates with conflicting labels | −0 |
| Exact normalized duplicates (one copy kept) | −922 |
| Retained | **17,170** |

No normalized text appears with both labels, so the conflict rule in `train.py` never fires on this
dataset.

## Near-duplicate groups

MinHash LSH (3-word shingles, 64 permutations, threshold 0.85) joined 1,250 of the 17,170 emails
into 472 multi-member groups; the other 15,920 emails are singletons. The largest group has 22
members. No group mixes labels and no group spans two splits, so the group-stratified split behaves
as intended.

**Sampled matches.** One random pair was drawn from each of 40 random multi-member groups. The
exact 3-shingle Jaccard similarity of the pair was ≥ 0.85 for 31 pairs, 0.5–0.85 for 9 and below 0.5
for none (median 0.915). Pairs below 0.85 are either chained through a third member (union-find
makes groups transitive) or MinHash estimation error; the lowest was 0.52. Reading every pair:

| Judgement | Pairs | Typical case |
| --- | ---: | --- |
| Same message, small edits | 27 | subject line changed, tracking token or recipient list differs, re-sent spam |
| Same template, different content | 9 | `use Perl` daily mailer, pipeline actuals report, search-engine submission spam |
| Same conversation thread | 4 | a reply that quotes the earlier Enron message |
| Unrelated | 0 | |

All 40 groupings are defensible: none joins two unrelated emails. Grouping template and thread
matches is the conservative choice for leakage, because these share long spans of text.

## Residual near duplicates across train and test

MinHash with 64 permutations misses some pairs above the threshold. For every test email the five
most similar training emails by TF-IDF cosine were rescored with exact 3-shingle Jaccard.

| Nearest training neighbour | Test emails | Safe / Phishing | Same label |
| --- | ---: | ---: | ---: |
| Jaccard ≥ 0.85 (missed by the grouping) | 37 | 7 / 30 | 37 |
| Jaccard ≥ 0.5 | 359 | 124 / 235 | 359 |

Manual reading of the 30 most similar test–train pairs found 20 copies of the same message, 9 uses
of the same template and 1 pair from the same thread. Phishing-labelled spam campaigns account for
most of the overlap.

The three models make almost no errors on these 359 test emails (LR 0, SVM 0, DistilBERT 1).
Removing them shows how much of the headline score comes from campaigns seen during training:

| Test subset | Emails | LR F1 | SVM F1 | DistilBERT F1 |
| --- | ---: | ---: | ---: | ---: |
| Full test split | 2,466 | 97.77% | 98.05% | 97.06% |
| Without Jaccard ≥ 0.85 neighbours | 2,429 | 97.69% | 97.98% | 96.96% |
| Without Jaccard ≥ 0.5 neighbours | 2,107 | 96.97% | 97.36% | 96.10% |

The ranking of the models does not change, and the 37 missed near duplicates move F1 by about 0.1
points. Template-level overlap (Jaccard ≥ 0.5) is worth 0.7–1.0 points for every model. The
reported test F1 therefore measures detection of campaigns similar to the training data, which is
realistic for a spam filter, but it overstates performance on new campaigns.

## Label inspection

A fixed random sample of 50 phishing-labelled and 30 safe-labelled emails was read in full.

| Phishing-labelled sample (n = 50) | Emails |
| --- | ---: |
| Credential phishing (impersonates a bank and asks the reader to restore account access) | 1 |
| Prize or advance-fee scam asking for contact details | 2 |
| Investment or document fraud (penny-stock pumps, fake degrees and licences, money chains) | 8 |
| Commercial spam (pharmacy, adult, replica goods, loans, software, printer supplies) | 35 |
| Obfuscated or word-salad spam | 4 |

| Safe-labelled sample (n = 30) | Emails |
| --- | ---: |
| Enron business email | 11 |
| Mailing-list post (linguistics lists, SpamAssassin and Linux lists) | 16 |
| Subscribed newsletter (Motley Fool, Lockergnome) | 2 |
| Questionable: unsolicited 401(k) pitch to Enron employees | 1 |

Every phishing-labelled email in the sample is unwanted, so the label is consistent with
"spam or scam". Only 3 of 50 (6%, Wilson 95% interval 2.1–16.2%) are phishing in the narrow sense of
luring the reader into giving credentials or personal data. A keyword proxy agrees: an account or
credential word within 200 characters of *verify/confirm/update/suspend/validate* appears in 1.8% of
phishing-labelled and 0.8% of safe-labelled emails. One of the 30 safe emails is arguably spam.

The task the models learn is therefore closer to **spam versus ham** than to phishing detection.
The report keeps the dataset's class names, but its conclusions apply to this labelling scheme.

## Source and format signals

The dataset merges several older corpora. Their preprocessing leaves visible traces that differ by
class:

| Signal (share of emails) | Safe | Phishing |
| --- | ---: | ---: |
| Contains the word `enron` | 20.8% | 0.02% |
| Contains an uppercase letter | 36.4% | 20.0% |
| Pre-tokenized punctuation (`word , word`) | 62.9% | 74.9% |
| Raw URL (`http://` or `www.`) | 31.0% | 10.8% |

The URL row is a formatting effect, not a content effect: the tokenized corpora write links as
`http : / / www . example . com`, which the raw-URL pattern does not match. In the test split all
318 emails that mention `enron` are safe, and the models misclassify 2 (LR), 1 (SVM) and 5
(DistilBERT) of them. The linear models give `enron` one of their largest negative weights (see
[FEATURE_ANALYSIS.md](FEATURE_ANALYSIS.md)). Such source cues help on this test split and would not
transfer to mail from other organisations.

## Length distributions

Token counts use the deployed DistilBERT tokenizer, including the two special tokens.

| Split / class | Emails | Median words | Median tokens | Tokens p25–p75 | > 128 | > 256 | > 512 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train / safe | 7,622 | 190 | 282 | 134–536 | 76.1% | 54.3% | 26.4% |
| Train / phishing | 4,643 | 145 | 200 | 101–423 | 66.3% | 39.2% | 20.7% |
| Validation / safe | 1,501 | 189 | 288 | 131–525 | 75.5% | 54.8% | 26.1% |
| Validation / phishing | 938 | 149 | 206 | 109–450 | 66.6% | 40.5% | 21.7% |
| Test / safe | 1,572 | 189 | 282 | 128–550 | 74.9% | 53.2% | 27.0% |
| Test / phishing | 894 | 148 | 204 | 109–446 | 67.0% | 38.3% | 22.1% |
| All / safe | 10,695 | 190 | 283 | 133–536 | 75.9% | 54.2% | 26.4% |
| All / phishing | 6,475 | 147 | 201 | 103–432 | 66.4% | 39.3% | 21.1% |

Safe emails are longer than phishing emails in every split, and the three splits have nearly the
same distributions. Overall 72.1% of validation and test emails exceed 128 tokens and 47.8–49.3%
exceed 256 tokens, which matches the truncation rates in
[LENGTH_ABLATION.md](LENGTH_ABLATION.md). Because truncation hits safe emails more often, a
128-token model loses more context on the class it must not flag, which is consistent with the
128-token DistilBERT having more false positives (34) than the linear models (21 each).

## Limitations

- The pair sample covers 40 of 472 groups and the label sample 80 of 17,170 emails; the category
  shares carry wide intervals.
- The residual search keeps five TF-IDF candidates per test email, so it can still miss pairs whose
  word overlap is high but whose TF-IDF profile differs. It also checks only train–test overlap,
  not train–validation.
- Categories were assigned by one reader. Borderline cases (a pharmacy "refill notification",
  an unsolicited 401(k) pitch) are noted in `audit_review.csv`.
