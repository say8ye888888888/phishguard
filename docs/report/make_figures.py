"""Draw the report figures from artifacts/report_data.json into docs/report/latex/figures/.

Needs only matplotlib and numpy:
    python -m venv .cache/figvenv && .cache/figvenv/bin/pip install matplotlib==3.9.2
    .cache/figvenv/bin/python docs/report/make_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = json.loads((ROOT / 'artifacts' / 'report_data.json').read_text(encoding='utf-8'))
OUT = ROOT / 'docs' / 'report' / 'latex' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)

# Validated categorical order (light surface): blue, orange, aqua, violet.
# Fixed per entity across every figure.
COLOR = {'lr': '#257de0', 'svm': '#f47230', 'distilbert': '#00b894', 'd256': '#6a4ce2'}
LABEL = {'lr': 'LR', 'svm': 'Linear SVM', 'distilbert': 'DistilBERT-128', 'd256': 'DistilBERT-256'}
CLASS_COLOR = {'0': '#257de0', '1': '#f47230'}
TEXT, MUTED, GRID = '#191919', '#666666', '#e3e3e3'

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Liberation Serif', 'DejaVu Serif'],  # TrueType only (NeurIPS: Type 1 or TrueType)
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'axes.edgecolor': MUTED, 'axes.labelcolor': TEXT, 'xtick.color': MUTED,
    'ytick.color': MUTED, 'text.color': TEXT, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5, 'axes.axisbelow': True,
    'legend.frameon': False, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'pdf.fonttype': 42,
})


def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf')
    fig.savefig(OUT / f'{name}.png', dpi=200)
    plt.close(fig)


def token_lengths():
    hist = DATA['token_histogram']
    edges = np.array(hist['edges'])
    fig, ax = plt.subplots(figsize=(3.3, 1.9))
    for label, name in (('0', 'Safe'), ('1', 'Phishing')):
        density = np.array(hist[label]) / hist['n'][label]
        ax.stairs(density * 100, edges, color=CLASS_COLOR[label], linewidth=1.4,
                  label=f"{name} (n={hist['n'][label]:,}, median {hist['median'][label]:.0f})")
    for limit in (128, 256, 512):
        ax.axvline(limit, color=MUTED, linewidth=0.7, linestyle=(0, (3, 2)))
        ax.text(limit * 0.93, 0.4, f'{limit} tokens', color=MUTED, fontsize=6, rotation=90, ha='right', va='bottom')
    ax.set_xscale('log')
    ax.set_xlabel('DistilBERT tokens per email (log scale)')
    ax.set_ylabel('Share of class (%)')
    ax.legend(loc='upper left', bbox_to_anchor=(0, 1.22), ncol=1)
    ax.grid(axis='x', visible=False)
    save(fig, 'token_lengths')


def length_ablation():
    fig, axes = plt.subplots(1, 2, figsize=(3.3, 1.9), sharey=True)
    rng = np.random.default_rng(0)
    for ax, split in zip(axes, ('validation', 'test')):
        rows = {row['max_length']: row for row in DATA['length_ablation'][split]}
        seeds = rows[128]['seeds']
        for i, seed in enumerate(seeds):
            a, b = rows[128]['f1_values'][i] * 100, rows[256]['f1_values'][i] * 100
            ax.plot([0, 1], [a, b], color='#bdbdbd', linewidth=0.8, zorder=1)
        for x, length, key in ((0, 128, 'distilbert'), (1, 256, 'd256')):
            values = np.array(rows[length]['f1_values']) * 100
            ax.scatter(np.full(len(values), x), values, s=22, color=COLOR[key], edgecolor='white', linewidth=0.8, zorder=3)
            mean = rows[length]['f1_mean'] * 100
            ax.plot([x - 0.18, x + 0.18], [mean, mean], color=TEXT, linewidth=1.2, zorder=2)
            ax.text(x + (0.22 if x else -0.22), mean, f'{mean:.2f}', ha='left' if x else 'right', va='center', fontsize=6.5)
        ax.set_xticks([0, 1], ['128', '256'])
        ax.set_xlim(-0.6, 1.6)
        ax.set_title(f'{split.capitalize()} split', pad=3)
        ax.set_xlabel('max_length (tokens)')
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('Phishing-class F1 (%)')
    save(fig, 'length_ablation')


def errors_by_length():
    buckets = DATA['length_buckets']
    keys = ['lr', 'svm', 'distilbert', 'd256']
    fig, ax = plt.subplots(figsize=(3.3, 1.95))
    width = 0.19
    x = np.arange(len(buckets))
    for i, key in enumerate(keys):
        rates = [b[f'{key}_errors'] / b['emails'] * 100 for b in buckets]
        bars = ax.bar(x + (i - 1.5) * width, rates, width * 0.88, color=COLOR[key], label=LABEL[key], edgecolor='white', linewidth=0.6)
        for bar, bucket in zip(bars, buckets):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05, str(bucket[f'{key}_errors']),
                    ha='center', va='bottom', fontsize=5.5, color=MUTED)
    ax.set_xticks(x, [f"{b['bucket']} tokens\n(n={b['emails']:,})" for b in buckets])
    ax.set_ylabel('Test error rate (%)')
    ax.legend(ncol=2, loc='upper left', bbox_to_anchor=(0, 1.25), columnspacing=1.0, handlelength=1.0)
    ax.grid(axis='x', visible=False)
    ax.set_ylim(0, 3.4)
    save(fig, 'errors_by_length')


def operating_points():
    fig, ax = plt.subplots(figsize=(3.3, 1.9))
    names = {'Logistic Regression': 'lr', 'Linear SVM': 'svm', 'DistilBERT': 'distilbert'}
    for name, key in names.items():
        points = DATA['operating_points'][name]
        targets = [p['target_fpr'] * 100 for p in points]
        recall = [p['recall'] * 100 for p in points]
        ax.plot(targets, recall, color=COLOR[key], linewidth=1.6, marker='o', markersize=4.5,
                markeredgecolor='white', markeredgewidth=0.8, label=LABEL[key])
    ax.set_xticks([0.5, 1, 2], ['0.5%', '1%', '2%'])
    ax.set_xlabel('Target false-positive rate (threshold set on validation)')
    ax.set_ylabel('Test recall (%)')
    ax.legend(loc='lower right')
    ax.grid(axis='x', visible=False)
    save(fig, 'operating_points')


def pr_curves():
    fig, ax = plt.subplots(figsize=(3.3, 2.0))
    names = {'Logistic Regression': 'lr', 'Linear SVM': 'svm', 'DistilBERT': 'distilbert'}
    for name, key in names.items():
        curve = DATA['pr_curves'][name]
        ax.plot(np.array(curve['recall']) * 100, np.array(curve['precision']) * 100, color=COLOR[key], linewidth=1.4,
                label=f"{LABEL[key]} (AP {curve['ap'] * 100:.2f})")
    ax.set_xlim(85, 100.5)
    ax.set_ylim(85, 100.5)
    ax.set_xlabel('Recall (%)')
    ax.set_ylabel('Precision (%)')
    ax.legend(loc='lower left')
    save(fig, 'pr_curves')


def cost_vs_f1():
    """Two panels on one shared F1 axis: training cost and inference cost (never a dual axis)."""
    cost = DATA.get('training_cost', {})
    linear = cost.get('linear', {})
    runs = {row['max_length']: row for run in cost.get('transformer_runs', []) for row in run['rows']}
    f1 = {key: DATA['bootstrap'][key]['f1'] * 100 for key in COLOR}
    train = {'lr': linear.get('lr', {}).get('final_model_seconds'), 'svm': linear.get('svm', {}).get('final_model_seconds'),
             'distilbert': runs.get(128, {}).get('training_seconds_total'), 'd256': runs.get(256, {}).get('training_seconds_total')}
    # Inference timed on the training machine (inference_cost.py), so both panels share one machine.
    bench = DATA['benchmark_intel']
    infer = {'lr': bench['Logistic Regression']['median_ms_per_email'], 'svm': bench['Linear SVM']['median_ms_per_email'],
             'distilbert': bench['DistilBERT-128']['median_ms_per_email'], 'd256': bench['DistilBERT-256']['median_ms_per_email']}
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.9), sharey=True)
    for ax, values, xlabel in ((axes[0], train, 'Training time (s, log)'), (axes[1], infer, 'Inference (ms/email, log)')):
        for key, value in values.items():
            if value is None:
                continue
            # Four series on one plane fail the all-pairs colour check, so identity is carried by labels.
            ax.scatter(value, f1[key], s=34, color='#4d4d4d', edgecolor='white', linewidth=0.9, zorder=3)
            ax.annotate(LABEL[key], (value, f1[key]), xytext=(0, 5), textcoords='offset points', ha='center', fontsize=6.3)
        ax.set_xscale('log')
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
        ax.set_xlabel(xlabel)
        ax.margins(x=0.35, y=0.25)
    axes[0].set_ylabel('Test F1 (%)')
    save(fig, 'cost_vs_f1')


def error_categories():
    rows = DATA['manual_review']['by_category']
    pretty = {
        'newsletter_or_business_style_spam': 'Newsletter-style spam', 'word_salad_padding': 'Word-salad padding',
        'obfuscated_spelling_or_wording': 'Obfuscated spelling', 'adult_or_pharma_spam_missed': 'Adult/pharma spam',
        'narrative_lead_in': 'Narrative lead-in', 'short_spam': 'Very short spam', 'quoted_or_markup_format': 'Quoted/markup format',
        'non_english': 'Non-English', 'short_message': 'Very short note', 'commercial_like_announcement': 'Commercial-like notice',
        'forwarded_news_or_joke': 'Forwarded news/joke', 'account_or_transaction_notice': 'Account/transaction notice',
        'business_terse_or_numeric': 'Terse trading note', 'newsletter': 'Subscribed newsletter'}
    keys = ['lr', 'svm', 'distilbert']
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.5), sharex=True)
    for ax, kind, title in ((axes[0], 'false_negative', 'False negatives (phishing predicted safe)'),
                            (axes[1], 'false_positive', 'False positives (safe predicted phishing)')):
        sub = [r for r in rows if r['type'] == kind]
        sub.sort(key=lambda r: r['emails'])
        y = np.arange(len(sub))
        height = 0.26
        for i, key in enumerate(keys):
            ax.barh(y + (i - 1) * height, [r[f'{key}_errors'] for r in sub], height * 0.9, color=COLOR[key],
                    label=LABEL[key], edgecolor='white', linewidth=0.5)
        ax.set_yticks(y, [f"{pretty[r['category']]} ({r['emails']})" for r in sub])
        ax.set_title(title, loc='left', pad=3)
        ax.grid(axis='y', visible=False)
        ax.set_xlabel('Errors in category')
    axes[0].legend(loc='lower right')
    fig.tight_layout(w_pad=1.5)
    save(fig, 'error_categories')


if __name__ == '__main__':
    token_lengths()
    length_ablation()
    errors_by_length()
    operating_points()
    pr_curves()
    cost_vs_f1()
    error_categories()
    print('Figures written to', OUT)
