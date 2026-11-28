"""Measure comparable end-to-end CPU inference on the fixed test split."""
import argparse
import hashlib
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
import sklearn
import torch
import transformers
from threadpoolctl import threadpool_limits
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from core import ART


MODELS = (
    ('Logistic Regression', 'lr'),
    ('Linear SVM', 'svm'),
    ('DistilBERT', 'distilbert'),
)
MODEL_FILES = {
    'lr': ART / 'lr.joblib',
    'svm': ART / 'svm.joblib',
    'distilbert': ART / 'distilbert' / 'model.safetensors',
}


def fingerprint(path):
    with path.open('rb') as model_file:
        return {'size': path.stat().st_size,
                'sha256': hashlib.file_digest(model_file, 'sha256').hexdigest()}


def load_runner(key, max_length):
    started = time.perf_counter()
    if key == 'distilbert':
        path = ART / 'distilbert'
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).to('cpu').eval()

        def predict(batches):
            predictions = []
            with torch.inference_mode():
                for batch in batches:
                    inputs = tokenizer(batch, padding=True, truncation=True,
                                       max_length=max_length, return_tensors='pt')
                    predictions.extend(model(**inputs).logits.argmax(dim=-1).tolist())
            return predictions
    else:
        model = joblib.load(ART / f'{key}.joblib')

        def predict(batches):
            return [int(value) for batch in batches for value in model.predict(batch)]

    return predict, (time.perf_counter() - started) * 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if min(args.batch_size, args.repeats, args.threads) < 1:
        parser.error('batch-size, repeats and threads must be positive')

    split_path = ART / 'split.csv'
    split_hash = hashlib.sha256(split_path.read_bytes()).hexdigest()
    frame = pd.read_csv(split_path)
    test = frame.loc[frame.split == 'test']
    if test.empty or not test.id.is_unique:
        raise ValueError('The fixed test split is empty or has duplicate IDs')
    saved = pd.read_csv(ART / 'predictions.csv').set_index('id')
    if set(saved.index) != set(test.id):
        raise ValueError('Saved predictions do not match the fixed test split')
    config = json.loads((ART / 'transformer_config.json').read_text(encoding='utf-8'))
    if config['split_sha256'] != split_hash:
        raise ValueError('The DistilBERT model was trained on another split')

    texts = test.text.astype(str).tolist()
    batches = [texts[i:i + args.batch_size] for i in range(0, len(texts), args.batch_size)]
    torch.set_num_threads(args.threads)
    results = {}
    with threadpool_limits(limits=args.threads):
        for name, key in MODELS:
            predict, load_ms = load_runner(key, config['max_length'])
            predict(batches[:1])  # Warm up without including this batch in timed runs.
            runs = []
            expected = saved.loc[test.id, f'{key}_pred'].to_numpy()
            for repeat in range(args.repeats):
                started = time.perf_counter()
                actual = predict(batches)
                elapsed_ms = (time.perf_counter() - started) * 1000
                if not np.array_equal(actual, expected):
                    raise ValueError(f'{name} predictions differ from saved test results')
                runs.append(elapsed_ms / len(test))
                print(f'{name}: run {repeat + 1}/{args.repeats}, {runs[-1]:.3f} ms/email', flush=True)
            results[name] = {
                'load_ms': load_ms,
                'runs_ms_per_email': runs,
                'median_ms_per_email': statistics.median(runs),
            }

    output = {
        'measured_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'device': 'CPU',
        'hardware': platform.platform(),
        'processor': platform.processor() or platform.machine(),
        'batch_size': args.batch_size,
        'repeats': args.repeats,
        'threads': args.threads,
        'warmup_batches': 1,
        'sample_count': len(test),
        'split_sha256': split_hash,
        'model_files': {key: fingerprint(path) for key, path in MODEL_FILES.items()},
        'transformer_max_length': config['max_length'],
        'timing': 'Raw email text to class prediction; includes TF-IDF or tokenization, excludes model loading and CSV I/O',
        'versions': {
            'python': platform.python_version(),
            'scikit-learn': sklearn.__version__,
            'torch': torch.__version__,
            'transformers': transformers.__version__,
        },
        'models': results,
    }
    destination = ART / 'benchmark.json'
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(destination)
    print(f'Saved {destination}', flush=True)


if __name__ == '__main__':
    main()
