# Manual review of all test errors

[ERROR_ANALYSIS.md](ERROR_ANALYSIS.md) counts the 80 test emails that at least one deployed model
misclassifies and tags them with text rules. This review reads all 80 in full: 36 false negatives
(phishing label, predicted safe) and 44 false positives (safe label, predicted phishing). It also
covers the 3 emails that only the 256-token DistilBERT (seed 42) gets wrong. Coverage is complete,
so no sampling procedure is involved.

Each email received one primary category, chosen from what the text shows, and a label assessment.
The categories describe the email, not the model's reasoning. A model's internal reason for an error
cannot be read off the text, so the links drawn below between categories and model types are
hypotheses that the per-model error counts support.

- Review sheet: `artifacts/manual_review.csv` (id, label, wrong models, category, label assessment, note)
- Summary: `artifacts/manual_review.json`, produced by `python manual_review.py`, which checks that
  the sheet covers exactly the emails with at least one error

## Label assessment

| Assessment | False negatives | False positives | Total |
| --- | ---: | ---: | ---: |
| Label agrees with the text | 30 | 42 | 72 |
| No visible spam payload (quotations or a fragment only) | 3 | 0 | 3 |
| Questionable label | 3 | 2 | 5 |

The questionable false negatives are a newsletter subscription confirmation, a rambling
time-travel plea, and an 18-token request for "the address of your agent in Saudi Arabia". None of
them contains an offer, link or lure. The questionable false positives are two German advertising
mailings (a job-fair invitation and a block of Fax2Mail sponsor ads). The three "no visible payload"
emails are spam padding with the offer stripped out (literary quotations and a 30-token typo
fragment). Eight of the 80 errors (10%) therefore come from labels that the text alone does not
support. A better model would not fix these.

## False negatives by category

| Category | Emails | LR | SVM | DistilBERT-128 | DistilBERT-256 | Median tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Newsletter- or business-style spam (stock reports, seminars, event ads) | 9 | 1 | 1 | 8 | 1 | 1,150 |
| Word-salad padding around a short offer | 8 | 7 | 5 | 2 | 1 | 232 |
| Obfuscated spelling or synonym-spun wording | 7 | 6 | 4 | 1 | 0 | 257 |
| Adult or pharmacy spam missed outright | 3 | 1 | 0 | 2 | 1 | 234 |
| Narrative lead-in (personal story before the pitch) | 3 | 1 | 1 | 2 | 1 | 787 |
| Very short spam | 3 | 2 | 2 | 2 | 2 | 30 |
| Quoted or markup-heavy format | 2 | 1 | 1 | 1 | 1 | 909 |
| Non-English | 1 | 0 | 0 | 1 | 0 | 697 |

Two patterns separate the model families.

- **The linear models miss diluted and misspelled spam.** Word-salad padding (random dictionary
  words or literary quotations) and character obfuscation (`vlagrra`, `xanaex`, `ciaalis`) account for
  13 of LR's 19 false negatives and 9 of SVM's 14. Padding adds hundreds of neutral TF-IDF terms.
  Obfuscated words are rare or absent in the vocabulary, so they contribute no weight.
  DistilBERT's WordPiece tokenizer splits a misspelled word into familiar subwords, and it misses
  only 3 of these 15 emails.
- **The 128-token DistilBERT misses long spam that opens like a newsletter.** Eight of its 19
  false negatives are penny-stock reports, seminar adverts and event listings with a median length
  of 1,150 tokens. Their first 128 tokens read like financial or event news. The 256-token model
  classifies 7 of these 8 correctly.

## False positives by category

| Category | Emails | LR | SVM | DistilBERT-128 | DistilBERT-256 | Median tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Very short personal or work note | 12 | 9 | 10 | 7 | 4 | 21 |
| Commercial-sounding announcement (job ad, book notice, giveaway) | 6 | 1 | 1 | 5 | 3 | 245 |
| Forwarded news story or joke | 6 | 3 | 2 | 4 | 2 | 360 |
| Account or transaction notice (order confirmation, password update) | 5 | 3 | 1 | 4 | 2 | 376 |
| Non-English (Polish, German, Yiddish) | 5 | 3 | 3 | 5 | 4 | 618 |
| Terse business or trading note with prices | 4 | 0 | 1 | 4 | 3 | 307 |
| Subscribed newsletter | 3 | 1 | 1 | 3 | 3 | 1,044 |
| Markup-heavy page (CSS, ASCII art) | 3 | 1 | 2 | 2 | 2 | 4,878 |

- **Short messages fool every model.** Twelve false positives have a median of 21 tokens
  ("promotion congrads !!!!", "fortune here's the fortune link . . ."), and all three models get 5 of
  them wrong. They consist almost entirely of words such as *congratulations*, *fortune*, *money* or a
  bare link, which the training data associates with spam, and contain little else. These emails
  fit in 128 tokens, so the 3 that the 256-token model fixes reflect differences between training runs.
  Input length plays no part in them.
- **Account and transaction notices are the hard negatives a real phishing filter would meet.**
  Order confirmations from Amazon and CDnow, a newsletter asking subscribers to update a user ID and
  password, an internal portal launch ("log into www.clickathome.net now"), and a list-server
  "membership on hold" notice all use the vocabulary of credential phishing. Only 5 such emails
  appear among the errors, because the dataset contains few credential-phishing positives (see
  [DATA_AUDIT.md](DATA_AUDIT.md)).
- **Non-English emails are flagged by default.** All 5 non-English safe emails in the error set
  are flagged by the 128-token DistilBERT, and 3 by every model. The training data is overwhelmingly
  English, and foreign-language mail in it is mostly spam.
- **The 128-token DistilBERT over-flags long legitimate prose.** Newsletters, trading notes and
  commercial-sounding list posts account for 12 of its 34 false positives but only 2 of LR's 21.
  Its view of these emails ends at the opening, where prices, offers and links concentrate.

## Shared and model-specific errors

| Scope | False negatives | False positives |
| --- | ---: | ---: |
| All three models | 3 | 11 |
| LR + SVM only | 10 | 6 |
| DistilBERT only | 16 | 19 |
| Other combinations or single linear model | 7 | 8 |

The 14 errors shared by all three models are mostly short messages (5), non-English mail (3) and
questionable labels. The 16 LR + SVM errors are word-salad and obfuscated spam on the negative side
and short notes on the positive side. The 35 DistilBERT-only errors are dominated by long emails.

## 128 versus 256 tokens on the same errors

| DistilBERT-128 errors by length | Errors | Correct at 256 | Still wrong at 256 |
| --- | ---: | ---: | ---: |
| ≤ 128 tokens | 15 | 4 | 11 |
| 129–256 tokens | 6 | 3 | 3 |
| > 256 tokens | 32 | 16 | 16 |

Longer input fixes half of the long-email errors: 7 newsletter-style spam emails, plus non-English,
forwarded and account-notice cases. The 16 long errors that remain are subscribed newsletters,
markup-heavy pages, German advertising, trading notes and quoted-format spam. Their spam or ham
evidence lies either beyond token 256 or in signals other than vocabulary. The 256-token model also
makes 3 errors that no deployed model makes: a journal call for papers (false positive), and two
spam emails whose first 256 tokens are a run of slashes or MIME headers (false negatives). Its net
error count is 33, compared with 53 for the 128-token model and 35 for the SVM.

## What changes in the report

- About 10% of the 80 error emails (8) are label or content problems. A classifier trained on these
  labels should not be expected to fix them, so they form a floor under the error count on this split.
- The linear models and DistilBERT fail on different emails: obfuscation and padding for TF-IDF,
  long newsletter-like openings for the 128-token transformer. This makes a combination of the two
  model families a reasonable next experiment.
- The account and transaction notices among the false positives are the cases closest to real
  phishing defence. The dataset has few of them, so the test F1 says little about them.

## Limitations

- A single reader assigned the categories, and each email has one primary category although several
  can apply (a short non-English note, for example). The notes column records the main secondary
  feature.
- Per-category counts are small. They describe this test split and do not estimate rates.
- The 256-token comparison uses the single seed-42 run whose predictions were saved. Other seeds
  would fix and break a somewhat different set of emails.
