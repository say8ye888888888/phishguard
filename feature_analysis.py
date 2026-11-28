"""Compare unigram-only TF-IDF with the saved unigram-plus-bigram baselines."""
import hashlib
import json
from datetime import datetime

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from core import ART


MODELS = {
    'Logistic Regression': ('lr', LogisticRegression),
    'Linear SVM': ('svm', LinearSVC),
}
TFIDF_PARAMS = dict(min_df=2, max_df=0.98, max_features=80000, sublinear_tf=True)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(path):
    with path.open('rb') as model_file:
        return {'size': path.stat().st_size,
                'sha256': hashlib.file_digest(model_file, 'sha256').hexdigest()}


def top_terms(model, count=10):
    terms = model.named_steps['tfidf'].get_feature_names_out()
    weights = model.named_steps['classifier'].coef_[0]
    order = weights.argsort()
    return {
        'safe': [{'term':str(terms[i]), 'weight':float(weights[i])} for i in order[:count]],
        'phishing': [{'term':str(terms[i]), 'weight':float(weights[i])} for i in order[-count:][::-1]],
    }


def main():
    split_path = ART / 'split.csv'
    results_path = ART / 'results.json'
    split = pd.read_csv(split_path)
    if not {'text', 'label', 'split', 'id', 'group'} <= set(split):
        raise ValueError('Saved split is missing required columns')
    if not split.id.is_unique or split.groupby('group').split.nunique().max() != 1:
        raise ValueError('Saved split has duplicate IDs or group leakage')
    train = split.loc[split.split == 'train']
    validation = split.loc[split.split == 'validation']
    if train.empty or validation.empty:
        raise ValueError('Training and validation subsets must be nonempty')
    saved_results = json.loads(results_path.read_text(encoding='utf-8'))

    results = {}
    for name, (key, classifier) in MODELS.items():
        c = saved_results[name]['best_C']
        saved_model = joblib.load(ART / f'{key}.joblib')
        saved_vectorizer = saved_model.named_steps['tfidf']
        saved_classifier = saved_model.named_steps['classifier']
        if (saved_classifier.C != c or saved_vectorizer.ngram_range != (1, 2)
                or any(getattr(saved_vectorizer, param) != value for param, value in TFIDF_PARAMS.items())):
            raise ValueError(f'{name} saved model differs from the main training configuration')
        main_f1 = float(f1_score(validation.label, saved_model.predict(validation.text)))
        if abs(main_f1 - saved_results[name]['validation_f1']) > 1e-12:
            raise ValueError(f'{name} saved model does not reproduce the reported validation F1')

        unigram = Pipeline([
            ('tfidf', TfidfVectorizer(ngram_range=(1, 1), **TFIDF_PARAMS)),
            ('classifier', classifier(C=c, max_iter=2000, random_state=42,
                                      **({'dual': True} if classifier is LinearSVC else {}))),
        ])
        unigram.fit(train.text, train.label)
        unigram_f1 = float(f1_score(validation.label, unigram.predict(validation.text)))
        results[name] = {
            'key': key,
            'C': c,
            'unigram': {
                'validation_f1': unigram_f1,
                'feature_count': len(unigram.named_steps['tfidf'].vocabulary_),
                'top_terms': top_terms(unigram),
            },
            'unigram_bigram': {
                'validation_f1': main_f1,
                'feature_count': len(saved_vectorizer.vocabulary_),
                'top_terms': top_terms(saved_model),
            },
            'delta_f1_percentage_points': (main_f1 - unigram_f1) * 100,
        }
        print(f'{name}: unigram F1={unigram_f1:.4f}; unigram+bigram F1={main_f1:.4f}', flush=True)

    output = {
        'generated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'split_sha256': sha256(split_path),
        'results_sha256': sha256(results_path),
        'model_files': {key: fingerprint(ART / f'{key}.joblib') for key, _ in MODELS.values()},
        'train_samples': len(train),
        'validation_samples': len(validation),
        'selection_rule': 'C fixed at the main model validation-selected value; only ngram_range changes',
        'tfidf_params': TFIDF_PARAMS,
        'models': results,
    }
    destination = ART / 'feature_analysis.json'
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(destination)
    print(f'Saved {destination}', flush=True)


if __name__ == '__main__':
    main()
