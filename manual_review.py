"""Summarise the manual review of every test error in artifacts/manual_review.csv.

The review sheet holds one row per test email that at least one deployed model
misclassifies, with a reviewer category, a label assessment and a note. This script
joins it with the saved predictions, the token counts from error_analysis.json and
the seed-42 256-token DistilBERT predictions, and writes artifacts/manual_review.json.
"""
import json
from collections import Counter

import pandas as pd

from core import ART

MODELS = ['lr', 'svm', 'distilbert']


def main():
    review = pd.read_csv(ART / 'manual_review.csv')
    predictions = pd.read_csv(ART / 'predictions.csv')
    long_run = pd.read_csv(ART / 'length_256_test_predictions.csv')[['id', 'distilbert_pred']]
    tokens = pd.DataFrame(json.loads((ART / 'error_analysis.json').read_text(encoding='utf-8'))['cases'])[['id', 'token_count']]
    frame = (predictions.drop(columns='text')
             .merge(long_run.rename(columns={'distilbert_pred': 'd256_pred'}), on='id', validate='one_to_one'))
    wrong_any = frame[[f'{m}_pred' for m in MODELS]].ne(frame.label, axis=0).any(axis=1)
    if set(frame.id[wrong_any]) != set(review.id):
        raise SystemExit('manual_review.csv does not cover exactly the emails with at least one error')
    data = review.merge(frame, on=['id', 'label'], validate='one_to_one').merge(tokens, on='id', validate='one_to_one')
    for m in MODELS + ['d256']:
        data[f'{m}_wrong'] = data[f'{m}_pred'] != data.label
    data['scope'] = data.pattern.map(lambda p: 'all three' if p.count('+') == 2 else
                                     ('LR + SVM' if p == 'lr + svm' else ('DistilBERT only' if p == 'distilbert' else 'other')))

    by_category = []
    for (kind, category), sub in data.groupby(['type', 'category']):
        by_category.append({'type': kind, 'category': category, 'emails': len(sub),
                            **{f'{m}_errors': int(sub[f'{m}_wrong'].sum()) for m in MODELS + ['d256']},
                            'all_three': int((sub.scope == 'all three').sum()),
                            'median_tokens': float(sub.token_count.median())})
    by_category.sort(key=lambda row: (row['type'], -row['emails']))

    d128 = data[data.distilbert_wrong]
    length_view = []
    for name, mask in (('<= 128 tokens', d128.token_count <= 128), ('129-256 tokens', d128.token_count.between(129, 256)),
                       ('> 256 tokens', d128.token_count > 256)):
        sub = d128[mask]
        length_view.append({'bucket': name, 'distilbert_128_errors': len(sub),
                            'fixed_by_256': int((~sub.d256_wrong).sum()), 'still_wrong_256': int(sub.d256_wrong.sum())})
    fixed = d128[~d128.d256_wrong]
    persistent = d128[d128.d256_wrong]
    only_256 = frame[(frame.d256_pred != frame.label) & ~wrong_any]

    output = {
        'reviewed_emails': len(data),
        'coverage': 'every test email misclassified by at least one deployed model; the errors made only by the 256-token model are listed in only_256_errors',
        'by_type': {k: int(v) for k, v in data.type.value_counts().items()},
        'label_assessment': {k: int(v) for k, v in data.label_assessment.value_counts().items()},
        'label_assessment_by_type': {f'{k[0]}/{k[1]}': int(v) for k, v in data.groupby(['type', 'label_assessment']).size().items()},
        'by_category': by_category,
        'scope_by_type': {f'{k[0]}/{k[1]}': int(v) for k, v in data.groupby(['type', 'scope']).size().items()},
        'distilbert_128_vs_256': length_view,
        'fixed_by_256_categories': dict(Counter(fixed.category)),
        'persistent_256_categories': dict(Counter(persistent.category)),
        'only_256_errors': [{'id': r.id, 'label': int(r.label)} for r in only_256.itertuples()],
        'd256_errors_total': int((frame.d256_pred != frame.label).sum()),
    }
    (ART / 'manual_review.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in output.items() if k != 'by_category'}, indent=1))
    print(pd.DataFrame(by_category).to_string(index=False))


if __name__ == '__main__':
    main()
