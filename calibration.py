"""Calibrate decision scores on validation and report operating points.

The test split is only used for reporting. Thresholds, Platt parameters and the
target false-positive rates are all chosen on the validation split, so the
numbers here stay comparable with the rest of the project.
"""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path

os.environ.setdefault('HF_HOME', str(Path(__file__).resolve().parent / '.cache' / 'huggingface'))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from core import ART

MODELS = (('Logistic Regression', 'lr'), ('Linear SVM', 'svm'), ('DistilBERT', 'distilbert'))
TARGET_FPRS = (0.005, 0.01, 0.02)


def read_json(name):
    return json.loads((ART / name).read_text(encoding='utf-8'))


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def ece(probabilities, labels, bins=10):
    """Expected calibration error over equal-width probability bins."""
    probabilities = np.asarray(probabilities)
    labels = np.asarray(labels)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        mask = (probabilities > lower) & (probabilities <= upper) if index else (probabilities >= lower) & (probabilities <= upper)
        if not mask.any():
            continue
        total += mask.sum() / len(probabilities) * abs(labels[mask].mean() - probabilities[mask].mean())
    return float(total)


def reliability(probabilities, labels, bins=10):
    edges = np.linspace(0.0, 1.0, bins + 1)
    points = []
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        mask = (probabilities > lower) & (probabilities <= upper) if index else (probabilities >= lower) & (probabilities <= upper)
        if mask.any():
            points.append({'predicted': float(probabilities[mask].mean()),
                           'observed': float(np.asarray(labels)[mask].mean()),
                           'count': int(mask.sum())})
    return points


def platt(scores, labels):
    """Fit p = sigmoid(a * score + b) on validation scores."""
    model = LogisticRegression(C=1e6, solver='lbfgs')
    model.fit(np.asarray(scores).reshape(-1, 1), labels)
    coefficients = {'a': float(model.coef_[0][0]), 'b': float(model.intercept_[0])}
    return lambda value: model.predict_proba(np.asarray(value).reshape(-1, 1))[:, 1], coefficients


def distilbert_scores(texts, max_length):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(ART / 'distilbert', local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(ART / 'distilbert', local_files_only=True).eval()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(texts), 32):
            inputs = tokenizer(texts[start:start + 32], return_tensors='pt', truncation=True,
                               max_length=max_length, padding=True)
            scores.extend(torch.softmax(model(**inputs).logits, dim=-1)[:, 1].tolist())
    return np.array(scores)


def operating_point(probabilities, labels, target_fpr):
    """Smallest threshold whose validation FPR stays within the target.

    FPR is monotone decreasing in the threshold, so the smallest admissible
    threshold is the one that keeps the most recall.
    """
    order = np.argsort(probabilities, kind='mergesort')
    sorted_probabilities = np.asarray(probabilities)[order]
    sorted_labels = np.asarray(labels)[order]
    negatives = sorted_labels == 0
    total_negatives = max(int(negatives.sum()), 1)
    # Fraction of negatives at or above each sorted position (ascending order).
    negatives_at_or_above = np.cumsum(negatives[::-1])[::-1] / total_negatives
    passing = np.where(negatives_at_or_above <= target_fpr)[0]
    if len(passing) == 0:
        return 1.0, 1.0
    index = int(passing[0])
    return float(sorted_probabilities[index]), float(negatives_at_or_above[index])


def evaluate(probabilities, labels, threshold):
    predicted = (np.asarray(probabilities) >= threshold).astype(int)
    labels = np.asarray(labels)
    tp = int(((predicted == 1) & (labels == 1)).sum())
    fp = int(((predicted == 1) & (labels == 0)).sum())
    fn = int(((predicted == 0) & (labels == 1)).sum())
    tn = int(((predicted == 0) & (labels == 0)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {'threshold': float(threshold), 'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'precision': float(precision), 'recall': float(recall), 'f1': float(f1),
            'fpr': float(fp / max(fp + tn, 1))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--targets', nargs='+', type=float, default=list(TARGET_FPRS),
                        help='Target validation false-positive rates, e.g. 0.005 0.01 0.02')
    args = parser.parse_args()

    split = pd.read_csv(ART / 'split.csv')
    predictions = pd.read_csv(ART / 'predictions.csv').set_index('id')
    validation = split[split.split == 'validation'].reset_index(drop=True)
    test = split[split.split == 'test'].reset_index(drop=True)
    if set(predictions.index) != set(test.id):
        raise SystemExit('predictions.csv does not match the saved test split')
    config = read_json('transformer_config.json')

    validation_scores = {}
    for name, key in MODELS:
        if key == 'distilbert':
            validation_scores[name] = distilbert_scores(validation.text.astype(str).tolist(), config['max_length'])
        else:
            model = joblib.load(ART / f'{key}.joblib')
            validation_scores[name] = model.decision_function(validation.text.astype(str))

    output = {
        'split_sha256': hashlib.sha256((ART / 'split.csv').read_bytes()).hexdigest(),
        'validation_samples': len(validation),
        'test_samples': len(test),
        'validation_positive_rate': float(validation.label.mean()),
        'test_positive_rate': float(test.label.mean()),
        'method': 'Platt scaling (logistic regression on the decision score) fitted on validation; '
                  'thresholds chosen on validation for a target false-positive rate; test only reports.',
        'hardware': platform.processor() or platform.machine(),
        'models': {},
    }

    for name, key in MODELS:
        raw_validation = validation_scores[name]
        raw_test = predictions[f'{key}_score'].to_numpy()
        if key == 'distilbert':
            base_validation = np.log(np.clip(raw_validation, 1e-6, 1 - 1e-6) / (1 - np.clip(raw_validation, 1e-6, 1 - 1e-6)))
            base_test = np.log(np.clip(raw_test, 1e-6, 1 - 1e-6) / (1 - np.clip(raw_test, 1e-6, 1 - 1e-6)))
            raw_test_probability = raw_test
        else:
            base_validation, base_test = raw_validation, raw_test
            raw_test_probability = None
        calibrate, coefficients = platt(base_validation, validation.label.to_numpy())
        calibrated_validation = calibrate(base_validation)
        calibrated_test = calibrate(base_test)

        entry = {
            'platt': coefficients,
            'raw_test': {'brier': None, 'ece': None, 'log_loss': None},
            'calibrated_test': {
                'brier': float(brier_score_loss(test.label, calibrated_test)),
                'ece': ece(calibrated_test, test.label),
                'log_loss': float(log_loss(test.label, calibrated_test, labels=[0, 1])),
                'reliability': reliability(calibrated_test, test.label),
            },
            'operating_points': [],
        }
        if raw_test_probability is not None:
            entry['raw_test'] = {
                'brier': float(brier_score_loss(test.label, raw_test_probability)),
                'ece': ece(raw_test_probability, test.label),
                'log_loss': float(log_loss(test.label, raw_test_probability, labels=[0, 1])),
            }
        else:
            # A margin has no probabilistic meaning before calibration.
            entry['raw_test'] = {'brier': None, 'ece': None, 'log_loss': None,
                                 'note': 'decision_function scores are unbounded margins, not probabilities'}
        entry['default_threshold'] = evaluate(calibrated_test, test.label, 0.5)
        for target in args.targets:
            threshold, validation_fpr = operating_point(calibrated_validation, validation.label.to_numpy(), target)
            point = evaluate(calibrated_test, test.label, threshold)
            point.update(target_fpr=float(target), validation_fpr=float(validation_fpr))
            entry['operating_points'].append(point)
        output['models'][name] = entry

    write_json(ART / 'calibration.json', output)
    for name, entry in output['models'].items():
        print(f"{name}: ECE {entry['calibrated_test']['ece']:.4f} Brier {entry['calibrated_test']['brier']:.4f}")
        for point in entry['operating_points']:
            print(f"  target FPR {point['target_fpr']:.1%} -> threshold {point['threshold']:.3f} "
                  f"test recall {point['recall']:.2%} precision {point['precision']:.2%} fpr {point['fpr']:.2%}")
    print('Saved artifacts/calibration.json')


if __name__ == '__main__':
    main()
