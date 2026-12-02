"""Collect the numbers behind the final report into artifacts/report_data.json.

Reads only saved artifacts (no model is reloaded except the DistilBERT tokenizer,
which counts tokens). The figure script docs/report/make_figures.py reads this
file, so the figures can be redrawn without torch or scikit-learn installed.
"""
import json
import os
from pathlib import Path

os.environ.setdefault('HF_HOME', str(Path(__file__).resolve().parent / '.cache' / 'huggingface'))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from core import ART
from stats import bootstrap_f1, mcnemar

MODELS = {'lr': 'Logistic Regression', 'svm': 'Linear SVM', 'distilbert': 'DistilBERT-128', 'd256': 'DistilBERT-256 (seed 42)'}


def read(name):
    return json.loads((ART / name).read_text(encoding='utf-8'))


def token_counts(texts):
    tokenizer = AutoTokenizer.from_pretrained(ART / 'distilbert', local_files_only=True)
    counts = []
    for start in range(0, len(texts), 128):
        counts.extend(tokenizer(texts[start:start + 128], truncation=False, return_length=True, verbose=False)['length'])
    return np.array(counts)


def main():
    results = read('results.json')
    predictions = pd.read_csv(ART / 'predictions.csv')
    long_run = pd.read_csv(ART / 'length_256_test_predictions.csv').rename(columns={'distilbert_pred': 'd256_pred', 'distilbert_score': 'd256_score'})
    frame = predictions.merge(long_run[['id', 'd256_pred', 'd256_score']], on='id', validate='one_to_one')
    frame['tokens'] = token_counts(frame.text.astype(str).tolist())
    y = frame.label.to_numpy()

    out = {'test_emails': len(frame)}
    out['bootstrap'] = {key: bootstrap_f1(y, frame[f'{key}_pred'], n_boot=2000, seed=0) for key in MODELS}
    pairs = [('svm', 'lr'), ('svm', 'distilbert'), ('lr', 'distilbert'), ('svm', 'd256'), ('d256', 'distilbert')]
    out['mcnemar'] = {f'{a}_vs_{b}': mcnemar(y, frame[f'{a}_pred'], frame[f'{b}_pred']) for a, b in pairs}
    out['errors'] = {key: int((frame[f'{key}_pred'] != y).sum()) for key in MODELS}

    buckets = []
    for name, mask in (('<=128', frame.tokens <= 128), ('129-256', frame.tokens.between(129, 256)), ('>256', frame.tokens > 256)):
        sub = frame[mask]
        buckets.append({'bucket': name, 'emails': int(len(sub)),
                        **{f'{key}_errors': int((sub[f'{key}_pred'] != sub.label).sum()) for key in MODELS},
                        'mcnemar_128_vs_256': mcnemar(sub.label, sub.distilbert_pred, sub.d256_pred)['p_value']})
    out['length_buckets'] = buckets

    # Token-length histograms over the whole retained dataset, by class.
    split = pd.read_csv(ART / 'split.csv')
    split_tokens = token_counts(split.text.astype(str).tolist())
    edges = np.unique(np.round(np.logspace(np.log10(3), np.log10(split_tokens.max() + 1), 41)).astype(int))
    out['token_histogram'] = {'edges': edges.tolist(),
                              **{str(label): np.histogram(split_tokens[split.label == label], bins=edges)[0].tolist() for label in (0, 1)},
                              'n': {str(label): int((split.label == label).sum()) for label in (0, 1)},
                              'median': {str(label): float(np.median(split_tokens[split.label == label])) for label in (0, 1)}}

    out['pr_curves'] = {name: {'precision': results[name]['pr_precision'], 'recall': results[name]['pr_recall'], 'ap': results[name]['ap']}
                        for name in results}
    calibration = read('calibration.json')['models']
    out['operating_points'] = {name: [{k: point[k] for k in ('target_fpr', 'recall', 'precision', 'fpr', 'threshold')} for point in model['operating_points']]
                               for name, model in calibration.items()}
    out['calibration'] = {name: {'ece': model['calibrated_test']['ece'], 'brier': model['calibrated_test']['brier'],
                                 'reliability': model['calibrated_test']['reliability']} for name, model in calibration.items()}
    out['length_ablation'] = {'validation': read('length_ablation_seeds.json'), 'test': read('length_ablation_test.json')}
    out['benchmark'] = read('benchmark.json')['models']
    if (ART / 'benchmark_intel.json').exists():
        out['benchmark_intel'] = read('benchmark_intel.json')['models']
    out['manual_review'] = read('manual_review.json')
    out['error_patterns'] = read('error_analysis.json')['patterns']
    if (ART / 'training_cost.json').exists():
        out['training_cost'] = read('training_cost.json')
    (ART / 'report_data.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    print(json.dumps({k: out[k] for k in ('errors', 'length_buckets', 'mcnemar')}, indent=1))
    print({k: (round(v['f1'] * 100, 2), round(v['lo'] * 100, 2), round(v['hi'] * 100, 2)) for k, v in out['bootstrap'].items()})


if __name__ == '__main__':
    main()
