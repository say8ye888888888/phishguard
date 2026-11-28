"""Summarize model disagreements and descriptive features on the fixed test set."""
import hashlib
import json
import os
import re
from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path

os.environ.setdefault('HF_HOME', str(Path(__file__).resolve().parent / '.cache' / 'huggingface'))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import pandas as pd
from transformers import AutoTokenizer

from core import ART


MODELS = {'lr': 'Logistic Regression', 'svm': 'Linear SVM', 'distilbert': 'DistilBERT'}
MODEL_SHORT = {'lr': 'LR', 'svm': 'SVM', 'distilbert': 'DistilBERT'}
FEATURES = {
    '含链接': re.compile(r'https?://|www\.', re.I),
    '紧急措辞': re.compile(r'\b(?:urgent|immediately|asap|act now|final notice|suspend(?:ed|sion)?|within\s+\d+\s+(?:hours?|days?))\b', re.I),
    '账户/凭据词': re.compile(r'\b(?:account|password|log[ -]?in|sign[ -]?in|verify|verification|credentials?|security code)\b', re.I),
    '引用/转发格式': re.compile(r'(?im)^\s*(?:>|from:|sent:|forwarded message|on .+ wrote:)'),
}
FEATURE_RULES = {
    '短邮件': '空白字符分词后少于 30 词',
    '含链接': '包含 http(s):// 或 www.',
    '紧急措辞': '包含预设英文紧急措辞',
    '账户/凭据词': '包含预设英文账户或凭据词',
    '引用/转发格式': '行首出现引用、From、Sent 或转发标记',
    '超出 DistilBERT 输入上限': '含特殊符号的 token 数超过已训练模型的 max_length',
    '未命中预设特征': '以上规则均未命中',
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def features_for(text, token_count, max_length):
    found = []
    if len(text.split()) < 30:
        found.append('短邮件')
    found.extend(name for name, pattern in FEATURES.items() if pattern.search(text))
    if token_count > max_length:
        found.append('超出 DistilBERT 输入上限')
    return found or ['未命中预设特征']


def main():
    predictions_path = ART / 'predictions.csv'
    split_path = ART / 'split.csv'
    config_path = ART / 'transformer_config.json'
    tokenizer_path = ART / 'distilbert' / 'tokenizer.json'
    frame = pd.read_csv(predictions_path)
    required = {'id', 'text', 'label'} | {f'{key}_pred' for key in MODELS}
    if not required <= set(frame) or not frame.id.is_unique:
        raise ValueError('Saved predictions are missing columns or contain duplicate IDs')
    if not frame.label.isin([0, 1]).all():
        raise ValueError('Labels must be 0 or 1')
    if any(not frame[f'{key}_pred'].isin([0, 1]).all() for key in MODELS):
        raise ValueError('Model predictions must be 0 or 1')
    split = pd.read_csv(split_path, usecols=['id', 'split'])
    if set(frame.id) != set(split.loc[split.split == 'test', 'id']):
        raise ValueError('Saved predictions do not match the fixed test split')
    config = json.loads(config_path.read_text(encoding='utf-8'))
    if config['split_sha256'] != sha256(split_path):
        raise ValueError('DistilBERT was trained on another split')

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path.parent, local_files_only=True)
    texts = frame.text.astype(str).tolist()
    token_counts = []
    for start in range(0, len(texts), 64):
        token_counts.extend(tokenizer(texts[start:start + 64], truncation=False,
                                      return_length=True, verbose=False)['length'])

    cases = []
    all_features = []
    overlap = Counter()
    model_errors = {key: {'误报': 0, '漏报': 0} for key in MODELS}
    for row, text, token_count in zip(frame.itertuples(index=False), texts, token_counts):
        found = features_for(text, token_count, config['max_length'])
        all_features.append(found)
        wrong = [key for key in MODELS if getattr(row, f'{key}_pred') != row.label]
        if not wrong:
            continue
        kind = '误报' if row.label == 0 else '漏报'
        for key in wrong:
            model_errors[key][kind] += 1
        overlap[tuple(wrong)] += 1
        cases.append({
            'id': row.id,
            'label': row.label,
            'type': kind,
            'wrong_models': wrong,
            'pattern': ' + '.join(wrong),
            'features': found,
            'token_count': token_count,
        })

    feature_summary = []
    any_wrong = frame[[f'{key}_pred' for key in MODELS]].ne(frame.label, axis=0).any(axis=1)
    for feature in FEATURE_RULES:
        selected = [i for i, found in enumerate(all_features) if feature in found]
        subset = frame.iloc[selected]
        feature_summary.append({
            'feature': feature,
            'test_samples': len(selected),
            'any_model_errors': int(any_wrong.iloc[selected].sum()),
            'errors_by_model': {
                key: int((subset[f'{key}_pred'] != subset.label).sum()) for key in MODELS
            },
        })

    patterns = []
    for size in (1, 2, 3):
        for combo in combinations(MODELS, size):
            display = ('三模型均错' if size == 3 else
                       '仅 ' + ' + '.join(MODEL_SHORT[key] for key in combo) + ' 错')
            patterns.append({'pattern': ' + '.join(combo), 'wrong_models': size,
                             'display': display, 'count': overlap[combo]})
    output = {
        'generated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'sources': {
            'predictions_sha256': sha256(predictions_path),
            'split_sha256': sha256(split_path),
            'config_sha256': sha256(config_path),
            'tokenizer_sha256': sha256(tokenizer_path),
        },
        'sample_count': len(frame),
        'any_model_errors': len(cases),
        'all_models_correct': len(frame) - len(cases),
        'max_length': config['max_length'],
        'models': MODELS,
        'model_errors': model_errors,
        'patterns': patterns,
        'feature_rules': FEATURE_RULES,
        'feature_summary': feature_summary,
        'cases': cases,
    }
    destination = ART / 'error_analysis.json'
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(destination)
    print(f'Analyzed {len(frame)} test emails; {len(cases)} had at least one wrong prediction.')
    print(f'Saved {destination}')


if __name__ == '__main__':
    main()
