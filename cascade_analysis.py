"""Exploratory: route only uncertain Linear SVM decisions to DistilBERT.

The Platt-calibrated SVM probability (coefficients from artifacts/calibration.json,
fitted on validation) decides most emails; an email whose probability falls
strictly inside (lo, hi) is passed to DistilBERT instead. Three fixed, round
bands are reported on test. When artifacts/distilbert_validation_predictions.csv
exists (written by inference_cost.py), the symmetric band (t, 1 - t) that gives the
fewest validation errors is also chosen on validation alone, with a routing cap of
10% of emails, and then applied once to test. For the 256-token model this uses the
same-machine seed-42 rerun (validation and test from one model). Writes artifacts/cascade_analysis.json.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from core import ART

BANDS = [(0.1, 0.9), (0.05, 0.95), (0.02, 0.98)]


def main():
    platt = json.loads((ART / 'calibration.json').read_text(encoding='utf-8'))['models']['Linear SVM']['platt']
    calibrate = lambda score: 1 / (1 + np.exp(-(platt['a'] * score + platt['b'])))
    split = pd.read_csv(ART / 'split.csv')
    val = split[split.split == 'validation']
    val_prob = calibrate(joblib.load(ART / 'svm.joblib').decision_function(val.text))
    val_y = val.label.to_numpy()
    val_pred = (val_prob >= 0.5).astype(int)
    test = pd.read_csv(ART / 'predictions.csv').merge(
        pd.read_csv(ART / 'length_256_test_predictions.csv')[['id', 'distilbert_pred']].rename(columns={'distilbert_pred': 'd256_pred'}),
        on='id', validate='one_to_one')
    prob = calibrate(test.svm_score.to_numpy())
    y = test.label.to_numpy()
    pred = (prob >= 0.5).astype(int)
    bands = {}
    for lo, hi in BANDS:
        in_val = (val_prob > lo) & (val_prob < hi)
        in_test = (prob > lo) & (prob < hi)
        row = {'validation_routed': int(in_val.sum()), 'validation_routed_share': float(in_val.mean()),
               'validation_svm_errors_routed': int((val_pred[in_val] != val_y[in_val]).sum()),
               'validation_svm_errors': int((val_pred != val_y).sum()),
               'test_routed': int(in_test.sum()), 'test_routed_share': float(in_test.mean()),
               'test_svm_errors_routed': int((pred[in_test] != y[in_test]).sum()), 'test_svm_errors': int((pred != y).sum()),
               'svm_calibrated_f1': float(f1_score(y, pred))}
        for key, column in (('distilbert_128', 'distilbert_pred'), ('distilbert_256', 'd256_pred')):
            routed = np.where(in_test, test[column].to_numpy(), pred)
            row[f'cascade_{key}_errors'] = int((routed != y).sum())
            row[f'cascade_{key}_f1'] = float(f1_score(y, routed))
        bands[f'{lo}-{hi}'] = row
        print(lo, hi, row)
    output = {'method': __doc__.strip(), 'bands': bands}
    val_path = ART / 'distilbert_validation_predictions.csv'
    if val_path.exists():
        dval = pd.read_csv(val_path).set_index('id').loc[val.id]
        assert (dval.label.to_numpy() == val_y).all()
        grid = np.round(np.arange(0.01, 0.50, 0.01), 2)
        tuned = {}
        # The validation predictions of the 256-token model come from the same-machine
        # seed-42 rerun (inference_cost.py), so its test predictions must come from that run too.
        intel_256 = pd.read_csv(ART / 'distilbert_256_intel_test_predictions.csv').set_index('id').loc[test.id]
        test_columns = {'distilbert_128': test.distilbert_pred.to_numpy(),
                        'distilbert_256': intel_256.distilbert_pred.to_numpy()}
        for key in ('distilbert_128', 'distilbert_256'):
            column = test_columns[key]
            candidates = []
            for t in grid:
                in_val = (val_prob > t) & (val_prob < 1 - t)
                if in_val.mean() > 0.10:
                    continue
                routed = np.where(in_val, dval[f'{key}_pred'].to_numpy(), val_pred)
                # Fewest validation errors; ties go to the band that routes fewer emails.
                candidates.append((int((routed != val_y).sum()), int(in_val.sum()), float(t)))
            errors, routed_count, t = min(candidates)
            in_test = (prob > t) & (prob < 1 - t)
            routed_test = np.where(in_test, column, pred)
            tuned[key] = {'threshold': t, 'band': [t, round(1 - t, 2)],
                          'validation_routed': routed_count, 'validation_routed_share': routed_count / len(val_y),
                          'validation_svm_errors': int((val_pred != val_y).sum()), 'validation_cascade_errors': errors,
                          'test_routed': int(in_test.sum()), 'test_routed_share': float(in_test.mean()),
                          'test_svm_errors': int((pred != y).sum()), 'test_cascade_errors': int((routed_test != y).sum()),
                          'test_svm_f1': float(f1_score(y, pred)), 'test_cascade_f1': float(f1_score(y, routed_test))}
            print('tuned', key, tuned[key])
        output['validation_tuned'] = {'grid': 't in 0.01..0.49 step 0.01, band (t, 1-t), validation routing share <= 10%',
                                      'models': tuned}
    (ART / 'cascade_analysis.json').write_text(json.dumps(output, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
