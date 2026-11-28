"""Turn --no-deploy ablation runs into dashboard artifacts.

Each training run writes into its own directory so the deployed model and the
saved test results stay untouched. This script collects one or more runs,
writes the validation rows the dashboard reads, and summarises repeated seeds.
"""
import argparse
import json
import shutil
import statistics
from datetime import datetime
from pathlib import Path

ROWS = ('max_length', 'validation_f1', 'training_seconds', 'validation_truncated_fraction')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def load_run(directory):
    run = Path(directory).resolve()
    history_dir = run / 'transformer-run'
    rows = read(history_dir / 'validation_results.json')
    config = read(run / 'transformer_config.json')
    progress = read(history_dir / 'progress.json')
    if not rows or any(field not in rows[0] for field in ROWS):
        raise SystemExit(f'{history_dir / "validation_results.json"} is missing expected fields')
    return run, rows, config, progress


def summarise(per_length):
    summary = []
    for length in sorted(per_length):
        scores = per_length[length]
        summary.append({
            'max_length': length,
            'seeds': sorted(scores),
            'f1_values': [round(scores[seed], 6) for seed in sorted(scores)],
            'f1_mean': statistics.fmean(scores.values()),
            'f1_sd': statistics.stdev(scores.values()) if len(scores) > 1 else None,
            'f1_min': min(scores.values()),
            'f1_max': max(scores.values()),
        })
    return summary


def test_scores(directory, config, progress):
    """Per-length test F1 for one run.

    Runs made after the per-length evaluation change store every length in
    length_test_metrics.json; older runs only kept the selected configuration,
    which is still usable as long as its length is recorded.
    """
    scores = {}
    rows_path = directory / 'length_test_metrics.json'
    if rows_path.exists():
        for row in read(rows_path):
            scores[row['max_length']] = row['f1']
        return scores
    metrics = progress.get('test_metrics') or {}
    if metrics.get('max_length'):
        scores[metrics['max_length']] = metrics['f1']
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='.cache/exp/length-ablation',
                        help='Primary run (its rows and histories are published to the dashboard)')
    parser.add_argument('--extra-run', nargs='*', default=[],
                        help='Additional runs, for example other seeds of the same comparison')
    parser.add_argument('--dest', default='artifacts', help='Artifact directory to update')
    parser.add_argument('--no-test-predictions', action='store_true',
                        help='Do not copy the selected model test predictions')
    args = parser.parse_args()

    dest = Path(args.dest).resolve()
    run, rows, config, progress = load_run(args.run)
    selected = progress.get('selected_length', config.get('max_length'))

    write(dest / 'length_ablation.json', [{field: row[field] for field in ROWS} for row in rows])
    write(dest / 'length_ablation_run.json', {
        'collected_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'selected_max_length': selected,
        'split_sha256': config.get('split_sha256'),
        'seed': config.get('seed'),
        'epochs': config.get('epochs'),
        'batch_size': config.get('batch_size'),
        'threads': config.get('threads'),
        'bf16': config.get('bf16'),
        'torch': config.get('torch'),
        'hardware': config.get('hardware'),
        'train_samples': config.get('train_samples'),
        'validation_samples': config.get('validation_samples'),
        'test_samples': config.get('test_samples'),
        'test_metrics_selected': {key: value for key, value in (progress.get('test_metrics') or {}).items()
                                  if key not in ('pr_precision', 'pr_recall')},
        'note': 'Validation comparison of input length with every other setting fixed. '
                'The deployed model in artifacts/distilbert is not modified by this run.',
    })
    for row in rows:
        source = run / 'transformer-run' / f"history-{row['max_length']}.json"
        if source.exists():
            shutil.copyfile(source, dest / 'transformer-run' / source.name)
    predictions = run / 'test_predictions.csv'
    if predictions.exists() and not args.no_test_predictions:
        target = dest / f'length_{selected}_test_predictions.csv'
        shutil.copyfile(predictions, target)
        print(f'Copied test predictions to {target}', flush=True)

    per_length = {}
    per_length_test = {}
    seeds = {}
    for directory in [run, *(Path(item).resolve() for item in args.extra_run)]:
        _, run_rows, run_config, run_progress = load_run(directory)
        seed = run_config.get('seed', 42)
        seeds.setdefault(seed, []).append(directory.name)
        for row in run_rows:
            per_length.setdefault(row['max_length'], {})[seed] = row['validation_f1']
        for length, score in test_scores(directory, run_config, run_progress).items():
            per_length_test.setdefault(length, {})[seed] = score
    summary = summarise(per_length)
    if len(seeds) > 1:
        write(dest / 'length_ablation_seeds.json', summary)
        print('Seeds:', {seed: sorted(names) for seed, names in seeds.items()}, flush=True)
    if per_length_test:
        write(dest / 'length_ablation_test.json', summarise(per_length_test))
        for item in summarise(per_length_test):
            spread = f" sd={item['f1_sd']:.4f}" if item['f1_sd'] is not None else ''
            print(f"test max_length={item['max_length']} mean={item['f1_mean']:.4f}{spread} seeds={item['seeds']}", flush=True)
    for item in summary:
        spread = f" sd={item['f1_sd']:.4f}" if item['f1_sd'] is not None else ''
        print(f"max_length={item['max_length']} mean={item['f1_mean']:.4f}{spread} "
              f"seeds={item['seeds']}", flush=True)
    print(f'Wrote {dest / "length_ablation.json"} with {len(rows)} rows', flush=True)


if __name__ == '__main__':
    main()
