"""Audit the saved split: cleaning counts, near-duplicate groups, residual cross-split
near duplicates, length distributions and fixed review samples.

Read-only with respect to the main experiment: it reads data/emails.csv,
artifacts/split.csv and artifacts/predictions.csv and never calls train.prepare
(which would rewrite split.csv). Outputs:
  artifacts/data_audit.json      machine-readable summary
  artifacts/audit_samples.csv    fixed random samples for manual review
Manual judgements are kept separately in artifacts/audit_review.csv and are merged
into data_audit.json when that file exists.
"""
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault('HF_HOME', str(Path(__file__).resolve().parent / '.cache' / 'huggingface'))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from transformers import AutoTokenizer

from core import ROOT, ART, normalize

SEED = 7607
PAIR_SAMPLES = 40
LABEL_SAMPLES = {1: 50, 0: 30}
RESIDUAL_JACCARD = 0.85   # the LSH threshold used by train.py
RELATED_JACCARD = 0.5
MODELS = {'lr': 'Logistic Regression', 'svm': 'Linear SVM', 'distilbert': 'DistilBERT'}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def shingles(normalized):
    words = normalized.split()
    return {' '.join(words[j:j + 3]) for j in range(max(1, len(words) - 2))}


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def percentiles(values):
    values = np.asarray(values)
    return {'n': int(len(values)), 'mean': float(values.mean()),
            **{f'p{q}': float(np.percentile(values, q)) for q in (5, 25, 50, 75, 95)},
            'max': int(values.max())}


def cleaning_counts(path):
    """Recount train.prepare's cleaning steps without writing anything."""
    raw = pd.read_csv(path).rename(columns={'Email Text': 'text', 'Email Type': 'label'})
    counts = {'raw_rows': len(raw), 'missing_text_or_label': int(raw[['text', 'label']].isna().any(axis=1).sum())}
    raw = raw.dropna(subset=['text', 'label']).copy()
    raw['label'] = raw.label.map({'Safe Email': 0, 'Phishing Email': 1})
    raw['text'] = raw.text.astype(str).str.strip()
    length_ok = raw.text.str.len().between(10, 200000)
    counts['outside_10_200000_chars'] = int((~length_ok).sum())
    raw = raw[length_ok].copy()
    raw['norm'] = raw.text.map(normalize)
    labels_per_group = raw.groupby('norm').label.nunique()
    conflicting = raw.norm.isin(labels_per_group[labels_per_group > 1].index)
    counts['conflicting_label_duplicate_rows'] = int(conflicting.sum())
    counts['conflicting_label_texts'] = int((labels_per_group > 1).sum())
    kept = raw[~conflicting]
    counts['exact_normalized_duplicates_dropped'] = int(len(kept) - kept.norm.nunique())
    counts['clean_rows'] = int(kept.norm.nunique())
    return counts


def group_audit(split, rng):
    sizes = split.groupby('group').size()
    multi = sizes[sizes > 1]
    groups = split.groupby('group')
    stats = {
        'groups': int(len(sizes)), 'singleton_groups': int((sizes == 1).sum()),
        'multi_member_groups': int(len(multi)), 'rows_in_multi_member_groups': int(multi.sum()),
        'largest_group': int(sizes.max()),
        'size_histogram': {str(k): int(v) for k, v in sizes.value_counts().sort_index().items()},
        'groups_with_mixed_labels': int((groups.label.nunique() > 1).sum()),
        'groups_spanning_splits': int((groups.split.nunique() > 1).sum()),
        'multi_member_groups_by_split': {k: int(v) for k, v in split[split.group.isin(multi.index)].groupby('split').group.nunique().items()},
    }
    # One random pair from each of PAIR_SAMPLES random multi-member groups.
    chosen = rng.choice(multi.index.to_numpy(), size=min(PAIR_SAMPLES, len(multi)), replace=False)
    pairs = []
    for group in chosen:
        members = split[split.group == group]
        a, b = members.sample(2, random_state=int(rng.integers(1 << 31)))[['id', 'text', 'label', 'split']].itertuples(index=False)
        pairs.append({'group': int(group), 'group_size': len(members), 'id_a': a.id, 'id_b': b.id,
                      'label': int(a.label), 'split': a.split,
                      'jaccard': jaccard(shingles(normalize(a.text)), shingles(normalize(b.text))),
                      'text_a': a.text, 'text_b': b.text})
    values = np.array([p['jaccard'] for p in pairs])
    stats['sampled_pairs'] = {'n': len(pairs), 'seed': SEED,
                              'jaccard_ge_0.85': int((values >= 0.85).sum()),
                              'jaccard_0.5_0.85': int(((values >= 0.5) & (values < 0.85)).sum()),
                              'jaccard_lt_0.5': int((values < 0.5).sum()),
                              'jaccard_median': float(np.median(values))}
    return stats, pairs


def residual_audit(split, predictions):
    """Nearest training email for every test email; exact shingle Jaccard on top candidates."""
    train = split[split.split == 'train'].reset_index(drop=True)
    test = split[split.split == 'test'].reset_index(drop=True)
    vectorizer = TfidfVectorizer(ngram_range=(1, 1), min_df=1, sublinear_tf=True)
    train_matrix = vectorizer.fit_transform(train.text.map(normalize))
    test_matrix = vectorizer.transform(test.text.map(normalize))
    train_shingles = [None] * len(train)
    rows = []
    for start in range(0, len(test), 256):
        similarity = (test_matrix[start:start + 256] @ train_matrix.T).toarray()
        top = np.argsort(-similarity, axis=1)[:, :5]
        for offset, candidates in enumerate(top):
            i = start + offset
            test_set = shingles(normalize(test.text[i]))
            best_j, best_value = -1, -1.0
            for j in candidates:
                if train_shingles[j] is None:
                    train_shingles[j] = shingles(normalize(train.text[j]))
                value = jaccard(test_set, train_shingles[j])
                if value > best_value:
                    best_j, best_value = int(j), value
            rows.append({'id': test.id[i], 'label': int(test.label[i]), 'nearest_train_id': train.id[best_j],
                         'nearest_train_label': int(train.label[best_j]), 'jaccard': best_value,
                         'cosine': float(similarity[offset, best_j])})
    nearest = pd.DataFrame(rows)
    result = {'method': 'TF-IDF cosine top-5 training candidates per test email, then exact 3-word shingle Jaccard on normalized text',
              'test_emails': len(nearest)}
    for name, threshold in (('ge_0.85', RESIDUAL_JACCARD), ('ge_0.5', RELATED_JACCARD)):
        hit = nearest[nearest.jaccard >= threshold]
        result[f'test_with_train_neighbor_{name}'] = int(len(hit))
        result[f'label_agreement_{name}'] = int((hit.label == hit.nearest_train_label).sum())
        result[f'by_label_{name}'] = {str(k): int(v) for k, v in hit.label.value_counts().sort_index().items()}
    # Sensitivity: test F1 with and without test emails that have a close training neighbour.
    merged = predictions.merge(nearest[['id', 'jaccard']], on='id', validate='one_to_one')
    sensitivity = {}
    for name, threshold in (('all', None), ('drop_ge_0.85', RESIDUAL_JACCARD), ('drop_ge_0.5', RELATED_JACCARD)):
        subset = merged if threshold is None else merged[merged.jaccard < threshold]
        sensitivity[name] = {'emails': int(len(subset)),
                             **{key: float(f1_score(subset.label, subset[f'{key}_pred'])) for key in MODELS}}
    result['f1_sensitivity'] = sensitivity
    near = merged[merged.jaccard >= RELATED_JACCARD]
    result['errors_on_related_test_emails'] = {key: int((near[f'{key}_pred'] != near.label).sum()) for key in MODELS}
    return result, nearest


def length_audit(split):
    tokenizer = AutoTokenizer.from_pretrained(ART / 'distilbert', local_files_only=True)
    texts = split.text.astype(str).tolist()
    tokens = []
    for start in range(0, len(texts), 128):
        tokens.extend(tokenizer(texts[start:start + 128], truncation=False, return_length=True, verbose=False)['length'])
    frame = split[['id', 'label', 'split']].copy()
    frame['chars'] = split.text.str.len().to_numpy()
    frame['words'] = split.text.str.split().str.len().to_numpy()
    frame['tokens'] = tokens
    table = {}
    for (part, label), sub in frame.groupby(['split', 'label']):
        table[f'{part}/{label}'] = {'chars': percentiles(sub.chars), 'words': percentiles(sub.words),
                                    'tokens': percentiles(sub.tokens),
                                    **{f'truncated_at_{n}': float((sub.tokens > n).mean()) for n in (128, 256, 512)}}
    for label, sub in frame.groupby('label'):
        table[f'all/{label}'] = {'chars': percentiles(sub.chars), 'words': percentiles(sub.words),
                                 'tokens': percentiles(sub.tokens),
                                 **{f'truncated_at_{n}': float((sub.tokens > n).mean()) for n in (128, 256, 512)}}
    for part, sub in frame.groupby('split'):
        table[f'{part}/all'] = {'tokens': percentiles(sub.tokens),
                                **{f'truncated_at_{n}': float((sub.tokens > n).mean()) for n in (128, 256, 512)}}
    return table, frame


def style_audit(split):
    """Surface-format signals that differ by class and may act as source shortcuts."""
    text = split.text.astype(str)
    signals = {
        'pre_tokenized_punctuation': text.str.contains(r'\w \, \w|\w \. \w', regex=True),
        'subject_prefix': text.str.match(r'(?i)^\s*subject\s*:'),
        'has_uppercase_letter': text.str.contains(r'[A-Z]', regex=True),
        'mentions_enron': text.str.contains(r'(?i)\benron\b', regex=True),
        'has_url': text.str.contains(r'(?i)https?://|www\.', regex=True),
        'has_html_tag': text.str.contains(r'(?i)<\s*(?:html|a |br|p>|font|table|td)', regex=True),
        # Account/credential noun within 200 characters of a verify/suspend-style verb.
        'credential_lure_pattern': text.str.contains(
            r'(?is)(?:paypal|ebay|bank|account|password|log ?in|sign ?in).{0,200}(?:verify|confirm|update|suspend|unusual|validate)'
            r'|(?:verify|confirm|update|suspend|validate).{0,200}(?:paypal|ebay|bank|account|password)', regex=True),
    }
    out = {}
    for name, mask in signals.items():
        out[name] = {str(label): float(mask[split.label == label].mean()) for label in (0, 1)}
    return out


def label_samples(split, rng):
    rows = []
    for label, n in LABEL_SAMPLES.items():
        pool = split[split.label == label]
        picked = pool.sample(n, random_state=int(rng.integers(1 << 31)))
        rows.extend({'sample_type': f'label_{label}', 'id': r.id, 'label': int(r.label), 'split': r.split,
                     'text': r.text} for r in picked.itertuples(index=False))
    return rows


def main():
    rng = np.random.default_rng(SEED)
    split = pd.read_csv(ART / 'split.csv')
    predictions = pd.read_csv(ART / 'predictions.csv')
    groups, pairs = group_audit(split, rng)
    labels = label_samples(split, rng)
    residual, nearest = residual_audit(split, predictions)
    lengths, length_frame = length_audit(split)
    output = {
        'generated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'sources': {'emails_sha256': sha256(ROOT / 'data/emails.csv'), 'split_sha256': sha256(ART / 'split.csv'),
                    'predictions_sha256': sha256(ART / 'predictions.csv')},
        'seed': SEED,
        'cleaning': cleaning_counts(ROOT / 'data/emails.csv'),
        'near_duplicate_groups': groups,
        'residual_test_train_overlap': residual,
        'length_distributions': lengths,
        'style_signals_by_label': style_audit(split),
    }
    samples = pd.DataFrame(
        [{'sample_type': 'near_duplicate_pair', 'id': p['id_a'], 'id_b': p['id_b'], 'label': p['label'], 'split': p['split'],
          'group_size': p['group_size'], 'jaccard': round(p['jaccard'], 3), 'text': p['text_a'][:700], 'text_b': p['text_b'][:700]} for p in pairs]
        + [{**row, 'text': row['text'][:900]} for row in labels])
    top_residual = nearest.sort_values('jaccard', ascending=False)
    top_residual = top_residual[top_residual.jaccard >= RELATED_JACCARD]
    text_by_id = split.set_index('id').text
    residual_rows = [{'sample_type': 'residual_test_train', 'id': r.id, 'id_b': r.nearest_train_id, 'label': r.label,
                      'split': 'test', 'jaccard': round(r.jaccard, 3), 'text': text_by_id[r.id][:700],
                      'text_b': text_by_id[r.nearest_train_id][:700]} for r in top_residual.head(30).itertuples(index=False)]
    samples = pd.concat([samples, pd.DataFrame(residual_rows)], ignore_index=True)
    samples.to_csv(ART / 'audit_samples.csv', index=False)
    length_frame.to_csv(ROOT / '.cache' / 'audit_lengths.csv', index=False)
    review_path = ART / 'audit_review.csv'
    if review_path.exists():
        review = pd.read_csv(review_path)
        output['manual_review'] = {
            sample_type: {str(k): int(v) for k, v in sub.judgement.value_counts().items()}
            for sample_type, sub in review.groupby('sample_type')}
        output['sources']['audit_review_sha256'] = sha256(review_path)
    (ART / 'data_audit.json').write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: output[k] for k in ('cleaning', 'near_duplicate_groups')}, indent=1))
    print(json.dumps(residual, indent=1))
    print(json.dumps(output['style_signals_by_label'], indent=1))


if __name__ == '__main__':
    main()
