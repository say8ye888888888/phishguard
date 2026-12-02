"""Separate final-model training time from the cost of the C search, on one machine.

Nothing under artifacts/ that the main experiment uses is rewritten: the script
refits LR and SVM in memory, checks that the refit reproduces the saved
validation F1 values and the saved joblib models, and writes only
artifacts/training_cost.json.

Stages timed for every C in {0.5, 1, 2} (the grid in train.py):
  vectorize  TF-IDF fit_transform on the 12,265 training emails
  fit        classifier fit on the TF-IDF matrix
  validate   TF-IDF transform + predict on the 2,439 validation emails
train.py refits the vectorizer for every C (it is part of the Pipeline), so the
search cost is the sum of all three stages over the grid. The final-model cost is
vectorize + fit for the selected C.

DistilBERT runs made with `train_transformer.py --out DIR --no-deploy` are read
from their saved trainer histories via --transformer-run.
"""
import argparse
import json
import os
import platform
import statistics
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from core import ART

GRID = [0.5, 1, 2]
CLASSIFIERS = {'lr': ('Logistic Regression', LogisticRegression), 'svm': ('Linear SVM', LinearSVC)}
# Per-seed training seconds of the five-seed length ablation (Apple M5 Pro, bf16,
# 6 threads), as recorded in docs/experiments/LENGTH_ABLATION.md.
ABLATION_SECONDS = {128: [207, 241, 230, 210, 203], 256: [469, 419, 457, 406, 406]}


def cpu_name():
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def vectorizer():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.98, max_features=80000, sublinear_tf=True)


def time_linear(train, val, key, repeats):
    name, cls = CLASSIFIERS[key]
    saved = json.loads((ART / 'results.json').read_text(encoding='utf-8'))[name]
    saved_f1 = {trial['C']: trial['validation_f1'] for trial in saved['trials']}
    rows = []
    for c in GRID:
        runs = []
        for _ in range(repeats):
            started = time.perf_counter()
            tfidf = vectorizer()
            matrix = tfidf.fit_transform(train.text)
            vectorized = time.perf_counter()
            model = cls(C=c, max_iter=2000, random_state=42).fit(matrix, train.label)
            fitted = time.perf_counter()
            score = f1_score(val.label, model.predict(tfidf.transform(val.text)), zero_division=0)
            validated = time.perf_counter()
            runs.append({'vectorize': vectorized - started, 'fit': fitted - vectorized,
                         'validate': validated - fitted, 'validation_f1': float(score)})
        median = {stage: statistics.median(run[stage] for run in runs) for stage in ('vectorize', 'fit', 'validate')}
        rows.append({'C': c, 'validation_f1': runs[0]['validation_f1'],
                     'matches_saved_f1': abs(runs[0]['validation_f1'] - saved_f1[c]) < 1e-12,
                     'median_seconds': median, 'runs': runs})
    selected = max(rows, key=lambda row: row['validation_f1'])
    final = selected['median_seconds']['vectorize'] + selected['median_seconds']['fit']
    search = sum(sum(row['median_seconds'].values()) for row in rows)
    # Refit the selected configuration once more and compare with the saved model.
    tfidf = vectorizer()
    model = cls(C=selected['C'], max_iter=2000, random_state=42).fit(tfidf.fit_transform(train.text), train.label)
    refit_scores = model.decision_function(tfidf.transform(val.text))
    saved_scores = joblib.load(ART / f'{key}.joblib').decision_function(val.text)
    return {
        'name': name, 'selected_C': selected['C'], 'saved_selected_C': saved['best_C'],
        'grid': rows,
        'final_model_seconds': final,
        'search_seconds': search,
        'search_over_final': search / final,
        'max_abs_score_diff_vs_saved_model': float(np.max(np.abs(refit_scores - saved_scores))),
        'saved_tuning_seconds_other_machine': saved['tuning_seconds'],
        'saved_hardware': saved['hardware'],
    }


def read_transformer_run(directory):
    run = Path(directory).resolve()
    config = json.loads((run / 'transformer-run' / 'run_config.json').read_text(encoding='utf-8'))
    summaries = json.loads((run / 'transformer-run' / 'validation_results.json').read_text(encoding='utf-8'))
    test_rows = {}
    if (run / 'length_test_metrics.json').exists():
        test_rows = {row['max_length']: row['f1'] for row in json.loads((run / 'length_test_metrics.json').read_text())}
    rows = []
    for summary in summaries:
        length = summary['max_length']
        history = json.loads((run / 'transformer-run' / f'history-{length}.json').read_text(encoding='utf-8'))
        evals = [entry['eval_runtime'] for entry in history if 'eval_runtime' in entry]
        final = next(entry for entry in history if 'train_runtime' in entry)
        rows.append({
            'max_length': length,
            'training_seconds_total': summary['training_seconds'],
            'trainer_train_runtime': final['train_runtime'],
            'per_epoch_validation_seconds': evals,
            'training_seconds_excluding_validation': final['train_runtime'] - sum(evals),
            'steps': final['step'],
            'validation_f1': summary['validation_f1'],
            'test_f1': test_rows.get(length),
            'validation_truncated_fraction': summary['validation_truncated_fraction'],
        })
    return {'directory': str(run), 'seed': config['seed'], 'epochs': config['epochs'], 'batch_size': config['batch_size'],
            'threads': config['threads'], 'precision': 'bf16' if config['bf16'] else 'fp32',
            'torch': config['torch'], 'hardware': config['hardware'] or cpu_name(), 'rows': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--threads', type=int, default=6, help='BLAS/OpenMP thread limit for the linear models')
    parser.add_argument('--transformer-run', nargs='*', default=[], help='--no-deploy DistilBERT run directories')
    parser.add_argument('--skip-linear', action='store_true', help='Reuse the linear timings already in training_cost.json')
    args = parser.parse_args()
    destination = ART / 'training_cost.json'
    previous = json.loads(destination.read_text(encoding='utf-8')) if destination.exists() else {}
    split = pd.read_csv(ART / 'split.csv')
    train, val = split[split.split == 'train'], split[split.split == 'validation']
    if args.skip_linear and 'linear' in previous:
        linear, linear_env = previous['linear'], previous['linear_environment']
    else:
        with threadpool_limits(args.threads):
            linear = {key: time_linear(train, val, key, args.repeats) for key in CLASSIFIERS}
        linear_env = {'cpu': cpu_name(), 'logical_cpus': os.cpu_count(), 'os': platform.platform(),
                      'python': platform.python_version(), 'scikit-learn': sklearn.__version__,
                      'thread_limit': args.threads, 'repeats': args.repeats, 'precision': 'float64 (scikit-learn default)',
                      'measured_at': datetime.now().astimezone().isoformat(timespec='seconds')}
    transformer_runs = [read_transformer_run(path) for path in args.transformer_run] or previous.get('transformer_runs', [])
    saved = json.loads((ART / 'results.json').read_text(encoding='utf-8'))['DistilBERT']
    output = {
        'linear_environment': linear_env,
        'linear': linear,
        'transformer_runs': transformer_runs,
        'transformer_recorded': {
            'deployed_128_run': {'training_seconds': saved['training_seconds'], 'hardware': saved['hardware'],
                                 'threads': saved['threads'], 'epochs': saved['epochs'],
                                 'note': 'Trainer.train() wall time of the shipped model; includes per-epoch validation and checkpoint saving'},
            'length_ablation_seconds': {'hardware': 'Apple M5 Pro, CPU, bf16, 6 threads',
                                        **{str(k): v for k, v in ABLATION_SECONDS.items()},
                                        'total_seconds': sum(sum(v) for v in ABLATION_SECONDS.values())},
        },
        'notes': [
            'Linear final-model time = TF-IDF fit_transform + classifier fit for the selected C; search time adds the other two C values and validation scoring for all three.',
            'DistilBERT training_seconds_total is Trainer.train() wall time and includes per-epoch validation and checkpoint saving; training_seconds_excluding_validation subtracts the logged eval_runtime values but still includes checkpoint saving.',
            'DistilBERT has no hyperparameter search in this project; its extra cost is checkpoint selection over two epochs and the optional length ablation.',
        ],
    }
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(json.dumps(output, indent=2), encoding='utf-8')
    temporary.replace(destination)
    for key, value in linear.items():
        print(value['name'], 'C', value['selected_C'], 'final %.2fs search %.2fs' % (value['final_model_seconds'], value['search_seconds']),
              'f1 match', all(row['matches_saved_f1'] for row in value['grid']),
              'score diff %.2e' % value['max_abs_score_diff_vs_saved_model'])
    for run in transformer_runs:
        for row in run['rows']:
            print('DistilBERT', row['max_length'], '%.0fs total, %.0fs excl. validation' % (row['training_seconds_total'], row['training_seconds_excluding_validation']))
    print('Saved', destination)


if __name__ == '__main__':
    main()
