"""Same-machine inference timing for all four configurations, plus validation predictions.

Uses the protocol of benchmark.py (raw text to label, batch 32, one warm-up batch,
median of N timed passes over the test split, model loading excluded) on the machine
that measured training cost, and adds DistilBERT-256. The 256-token weights come from
the --no-deploy run in .cache/exp/cost-intel (seed 42, same machine); inference time
does not depend on the weights, and its test predictions are checked against that
run's saved predictions.

While each DistilBERT model is loaded, its validation predictions are also saved so
that cascade_analysis.py can choose a routing band on validation.

Writes artifacts/benchmark_intel.json and artifacts/distilbert_validation_predictions.csv.
artifacts/benchmark.json and all baseline models are not touched.
"""
import argparse
import json
import os
import platform
import statistics
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault('HF_HOME', str(Path(__file__).resolve().parent / '.cache' / 'huggingface'))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from core import ART

D256_RUN = Path('.cache/exp/cost-intel')


def transformer_runner(path, max_length):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).to('cpu').eval()

    def predict(batches, with_scores=False):
        labels, scores = [], []
        with torch.inference_mode():
            for batch in batches:
                inputs = tokenizer(batch, padding=True, truncation=True,
                                   max_length=max_length, return_tensors='pt')
                logits = model(**inputs).logits
                labels.extend(logits.argmax(dim=-1).tolist())
                scores.extend(torch.softmax(logits, dim=-1)[:, 1].tolist())
        return (labels, scores) if with_scores else labels
    return predict


def linear_runner(key):
    model = joblib.load(ART / f'{key}.joblib')
    return lambda batches: [int(v) for batch in batches for v in model.predict(batch)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--d256-run', type=Path, default=D256_RUN)
    args = parser.parse_args()

    # best-model has the same weights as checkpoints-256/checkpoint-768, plus the tokenizer.
    d256_path = args.d256_run / 'transformer-run' / 'best-model'
    d256_config = json.loads((args.d256_run / 'transformer_config.json').read_text())
    deployed_config = json.loads((ART / 'transformer_config.json').read_text())
    if d256_config['split_sha256'] != deployed_config['split_sha256']:
        raise ValueError('The 256-token run used another split')

    split = pd.read_csv(ART / 'split.csv')
    test, val = split[split.split == 'test'], split[split.split == 'validation']
    saved = pd.read_csv(ART / 'predictions.csv').set_index('id').loc[test.id]
    saved_256 = pd.read_csv(args.d256_run / 'test_predictions.csv').set_index('id').loc[test.id]

    def batched(frame):
        texts = frame.text.astype(str).tolist()
        return [texts[i:i + args.batch_size] for i in range(0, len(texts), args.batch_size)]
    test_batches, val_batches = batched(test), batched(val)

    models = [
        ('Logistic Regression', 'lr', lambda: linear_runner('lr'), saved.lr_pred),
        ('Linear SVM', 'svm', lambda: linear_runner('svm'), saved.svm_pred),
        ('DistilBERT-128', 'distilbert_128',
         lambda: transformer_runner(ART / 'distilbert', deployed_config['max_length']), saved.distilbert_pred),
        ('DistilBERT-256', 'distilbert_256',
         lambda: transformer_runner(d256_path, 256), saved_256.distilbert_pred),
    ]
    torch.set_num_threads(args.threads)
    results, val_out = {}, pd.DataFrame({'id': val.id.to_numpy(), 'label': val.label.to_numpy()})
    with threadpool_limits(limits=args.threads):
        for name, key, load, expected in models:
            started = time.perf_counter()
            predict = load()
            load_ms = (time.perf_counter() - started) * 1000
            predict(test_batches[:1])
            runs = []
            for repeat in range(args.repeats):
                started = time.perf_counter()
                actual = predict(test_batches)
                runs.append((time.perf_counter() - started) * 1000 / len(test))
                if not np.array_equal(actual, expected.to_numpy()):
                    raise ValueError(f'{name} test predictions differ from the saved ones')
                print(f'{name}: run {repeat + 1}/{args.repeats}, {runs[-1]:.3f} ms/email', flush=True)
            results[name] = {'load_ms': load_ms, 'runs_ms_per_email': runs,
                             'median_ms_per_email': statistics.median(runs)}
            if key.startswith('distilbert'):
                labels, scores = predict(val_batches, with_scores=True)
                val_out[f'{key}_pred'] = labels
                val_out[f'{key}_score'] = scores
                f1 = 2 * ((val_out[f'{key}_pred'] == 1) & (val_out.label == 1)).sum() / (
                    (val_out[f'{key}_pred'] == 1).sum() + (val_out.label == 1).sum())
                results[name]['validation_f1'] = float(f1)
                print(f'{name}: validation F1 {f1:.4f}', flush=True)

    output = {
        'measured_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'device': 'CPU', 'hardware': platform.platform(),
        'processor': platform.processor() or platform.machine(),
        'batch_size': args.batch_size, 'repeats': args.repeats, 'threads': args.threads,
        'warmup_batches': 1, 'sample_count': len(test),
        'timing': 'Raw email text to class prediction; includes TF-IDF or tokenization, excludes model loading',
        'distilbert_256_weights': str(d256_path),
        'versions': {'python': platform.python_version(), 'torch': torch.__version__},
        'models': results,
    }
    (ART / 'benchmark_intel.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    val_out.to_csv(ART / 'distilbert_validation_predictions.csv', index=False)
    print('Saved artifacts/benchmark_intel.json and artifacts/distilbert_validation_predictions.csv')


if __name__ == '__main__':
    main()
