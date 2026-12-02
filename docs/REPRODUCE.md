# Reproducing PhishGuard from a clean clone

Tested on 2026-12-02 with a fresh `git clone` and a new virtual environment on Linux
(Python 3.12, Intel i5-14600KF, CPU only). Steps 1–4 were run in that clone and passed.
In step 5, `data_audit.py`, `manual_review.py`, `training_cost.py`, `inference_cost.py`, `cascade_analysis.py`,
`report_data.py` and `make_figures.py` were run in the working copy; the other scripts are
unchanged from earlier commits and were not re-run, so their times are estimates.

## 1. Clone with Git LFS

The dataset, the fixed split, the saved predictions and all three models are stored with
Git LFS (`.gitattributes`: `*.csv`, `*.joblib`, `*.safetensors`). Without LFS the clone
contains 130-byte pointer files and nothing will load.

```bash
git lfs install                      # once per machine
git clone https://github.com/say8ye888888888/phishguard.git
cd phishguard
git lfs ls-files                     # 7 files: data, split, predictions, lr/svm/distilbert
```

Check that the files are real content and not pointers:

```bash
ls -l artifacts/svm.joblib artifacts/distilbert/model.safetensors
# about 22 MB and 268 MB; a pointer file is ~130 bytes and starts with "version https://git-lfs"
```

If the clone was made before `git lfs install`, run `git lfs pull` inside it.

## 2. Create the environment

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-transformer.txt -r requirements-tests.txt
```

On Windows replace `.venv/bin/python` with `.venv\Scripts\python.exe`.
`requirements-environment.txt` lists the exact versions of the reference machine.

## 3. Check the installation

```bash
.venv/bin/python -m pytest tests -q          # 9 passed
HF_HOME="$PWD/.cache/huggingface" .venv/bin/python verify.py
# PASS: group isolation, sample IDs, saved metrics, prediction, dashboard, error cases
```

`verify.py` recomputes the saved metrics from `predictions.csv` and drives the three pages
with Streamlit's test API, including a DistilBERT prediction.

## 4. Check the demo in a browser

`verify.py` cannot upload files. `demo_check.py` starts the app and drives headless Chrome
over the DevTools protocol (Chrome or Chromium must be installed):

```bash
HF_HOME="$PWD/.cache/huggingface" .venv/bin/python demo_check.py
```

It checks, in order:

| Check | Expected |
| --- | --- |
| Empty input | the "开始分析" button is disabled |
| "填入可疑示例" → analyse | "疑似钓鱼邮件" and a response time, with the default SVM and again with DistilBERT |
| Input over 200,000 characters | "邮件过长" error |
| Chinese-only input | English-scope warning, prediction still shown |
| CSV upload (20 rows, `body` column) → batch → download | file has the original columns plus `prediction` |
| CSV with 2,400 rows | "共 2000 行" |
| CSV with a header only | "CSV 中没有数据行" |
| 实验看板 | all six sections, plus the multi-seed and test-set ablation tables |
| 错误案例 → 错误组合「三模型均错」 | "匹配 14 条"; an opened sample shows plain text |

To use the demo yourself:

```bash
HF_HOME="$PWD/.cache/huggingface" .venv/bin/python -I -m streamlit run app.py \
  --server.address 127.0.0.1 --server.port 8501
```

## 5. Regenerate the analyses (no retraining)

All scripts read saved artifacts and write JSON under `artifacts/`.

| Output | Command | Time |
| --- | --- | --- |
| Error statistics | `python error_analysis.py` | < 1 min |
| TF-IDF n-gram comparison | `python feature_analysis.py` | ~1 min |
| Calibration and operating points | `python calibration.py` | ~1 min |
| Data audit | `python data_audit.py` | < 1 min |
| Manual review summary | `python manual_review.py` | seconds |
| Linear training cost | `python training_cost.py --skip-linear` to reuse, or without the flag to re-time | ~2 min |
| Inference benchmark | `python benchmark.py` | ~3 min |
| Same-machine inference incl. DistilBERT-256, validation predictions | `python inference_cost.py` (needs `.cache/exp/cost-intel` from the training-cost run) | ~10 min |
| Cascade (band chosen on validation) | `python cascade_analysis.py`, after `inference_cost.py` | seconds |
| Report tables and figures | `python report_data.py`, then `docs/report/make_figures.py` | ~1 min |

`make_figures.py` needs only matplotlib, which is not in the project requirements:

```bash
python3 -m venv .cache/figvenv && .cache/figvenv/bin/pip install matplotlib==3.9.2
.cache/figvenv/bin/python docs/report/make_figures.py
```

## 6. Retraining (optional, overwrites the baseline)

`train.py` rewrites `split.csv`, both linear models, `results.json` and `predictions.csv`.
`train_transformer.py` without `--no-deploy` replaces `artifacts/distilbert`. Use an
output directory for experiments instead:

```bash
.venv/bin/python download_pretrained.py      # pinned revision, hash-checked
.venv/bin/python train_transformer.py --model .cache/distilbert-base-uncased \
  --lengths 128 256 --epochs 2 --batch-size 32 --threads 6 --seed 42 \
  --out .cache/exp/my-run --no-deploy
```

## 7. Report

The NeurIPS 2026 LaTeX source is in `docs/report/latex/` (`main.tex`, `sections/`,
`figures/`, `references.bib`, the official `neurips_2026.sty`). Upload the folder to
Overleaf and compile `main.tex` with pdfLaTeX and BibTeX.
