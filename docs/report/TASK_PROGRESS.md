# Task progress (Hu Yaozhong workstream)

Resume from the first unchecked item. Each item lists its outputs so a restart can
check what already exists on disk.

Ground rules
- Never run `train.py` or `train_transformer.py` without `--out ... --no-deploy`:
  they overwrite `artifacts/{lr,svm}.joblib`, `results.json`, `predictions.csv`.
- New measurements go to new files under `artifacts/` and `docs/experiments/`.
- Report: NeurIPS 2026 LaTeX under `docs/report/latex/` (compiled on Overleaf).

## Tasks

- [x] T0 Read code, artifacts and experiment docs; collect numbers for the report
- [x] T1 Dataset audit: near-duplicate match sampling, label inspection, length distributions
      - script `data_audit.py` -> `artifacts/data_audit.json`, `artifacts/audit_samples.csv`
      - doc `docs/experiments/DATA_AUDIT.md`
- [x] T2 Manual review of FP/FN (shared and model-specific), compare long emails with 256-token predictions
      - `artifacts/manual_review.csv`, doc `docs/experiments/MANUAL_REVIEW.md`
- [x] T3 Training and tuning cost: final fit vs C search, hardware/threads/precision
      - script `training_cost.py` -> `artifacts/training_cost.json`
      - doc `docs/experiments/TRAINING_COST.md`
- [x] T4 English final report, NeurIPS 2026 LaTeX
      - `docs/report/latex/main.tex`, `neurips_2026.sty`, `references.bib`, `figures/`
      - figure script `make_figures.py`
- [x] T5 Clean-clone reproduction doc incl. Git LFS; verify Streamlit demo (CSV upload, download, boundaries)
      - `docs/REPRODUCE.md`, README fixes
- [x] T6 Update `docs/report/contribution_list.md` checkboxes and final summary

## Log
- T1 DONE: data_audit.py, artifacts/audit_review.csv, docs/experiments/DATA_AUDIT.md.
- T3: linear timings done (`training_cost.py`, refit matches saved models). DistilBERT same-machine run started:
  `.cache/exp/cost-intel` (log `.cache/cost-intel.log`). When done: `python training_cost.py --skip-linear --transformer-run .cache/exp/cost-intel`.
  Baseline hashes before the run: `.cache/baseline_hashes.txt` (check with `sha256sum -c`).
- T2 DONE: artifacts/manual_review.csv (80 rows), manual_review.py -> manual_review.json, docs/experiments/MANUAL_REVIEW.md.
- T4 in progress: report_data.py -> artifacts/report_data.json; docs/report/make_figures.py (figures in docs/report/latex/figures, run with .cache/figvenv/bin/python);
  neurips_2026.sty copied from the official 2026 zip. main.tex being written; DistilBERT cost numbers are @@placeholders@@ until the cost run ends.
- T4: cascade_analysis.py -> artifacts/cascade_analysis.json (exploratory, post hoc).
- NOTE: long replies drop the connection. Report is split into docs/report/latex/sections/*.tex, written one file at a time.
- T3: DistilBERT-128 same-machine (i5-14600KF, fp32, 6 threads): 1367 s total, eval 36.2+36.5 s, val F1 97.37%. 256 run in progress.
- T4: main.tex + numbers.tex written. Sections to write (in order): abstract introduction related data method results ablation cost errors system discussion conclusion appendix.
- T4: sections done: abstract introduction related
- T4: sections done: abstract introduction related data
- T4: sections done: abstract introduction related data architecture method results
- T4: sections done: + ablation
- T4: sections done: + cost (256 numbers are macros in numbers.tex)
- T4: sections done: + errors
- T4: sections done: + system discussion
- T4: all sections written (+ conclusion appendix). Next: test compile with /tmp/tectonic/tectonic, fill 256 macros.
- T5: demo_check.py PASS in main venv (headless Chrome via CDP): empty input, example, >200k, non-English, CSV upload+download columns, 2000 cap, empty CSV. Clean-clone venv install running (/tmp/clean-clone, log /tmp/clean-pip.log).
- T5: clean clone /tmp/clean-clone (git clone + LFS smudge, fresh venv from requirements-transformer + tests): pytest 9 passed, verify.py PASS.
- T5: demo_check.py PASS in clean clone too. Next: docs/REPRODUCE.md + README fixes.
- T5: docs/REPRODUCE.md written; README fixed (LFS note, new doc links, dashboard count, demo_check). Pending: TRAINING_COST.md after 256 run.
- T3: TRAINING_COST.md written with 256 placeholders.
- T6: contribution_list.md updated.
- T4: categories figure resized to 5.5in; recompiled.
- T3: 256 run done: 3018 s (eval 79.9+77.9), val 98.18, test 98.11; baseline hashes OK. numbers.tex filled.
- ALL DONE 2026-12-02: cost ratios corrected (1/680 training vs 256), report compiles clean (15 pages).

## Follow-up (2026-12-02, no commit yet)
- [x] F1 recompile after abstract edit (15 pages)
- [x] F2 ERROR_ANALYSIS.md -> MANUAL_REVIEW.md pointer
- [x] F3 same-machine inference benchmark incl. DistilBERT-256 -> artifacts/benchmark_intel.json (benchmark.json untouched)
- [x] F4 DistilBERT validation predictions -> validation-tuned cascade
- [x] F5 README section 12 checklist: extend demo_check.py, tick verified items
- [x] F6 update report/docs with F3-F4, recompile
- F3: inference_cost.py -> benchmark_intel.json (LR 0.171, SVM 0.172, D128 16.4, D256 34.7 ms/email); benchmark.json hash unchanged.
- F4: cascade band tuned on validation: t=0.10 for both models; test errors 34 -> 28 (D128) / 27 (D256 rerun). Old 34->20 was a post-hoc pick; report now uses the tuned result.
- F6: body cut to 9 pages: demo section, limitations, token-length/ablation/PR/cost figures and error-overlap table moved to appendix. 14 pages total.
- F5: demo_check.py extended (DistilBERT detect, dashboard sections, all-three filter = 14); PASS; README section 12 ticked.
- FOLLOW-UP DONE 2026-12-02. pytest 9 passed, verify.py PASS, baseline hashes OK. Not committed.
- Deslop pass over docs/report/latex/sections (backup /tmp/sections.bak2); cost caveat shortened; compiles, body 9 pages, 14 total.
- Format check: bib venues normalised, author block in template \And style (name + student ID), course note as title footnote, British spelling, '72.3%' fix; body 9 pages, 14 total. Not committed.
- Affiliation restored; Appendix A Team contributions added (from contribution_list.md), ack shortened; --no-deploy rendering fixed. Body 9 pages, 15 total.
- Page-1 notice 'Preprint.' replaced by course line via \renewcommand{\@noticestring} in main.tex (sty untouched); title footnote removed.
- Overleaf PDF check: Overleaf references.bib was stale; appendix floats pinned with [H] (float pkg), demo section moved before figures; figures re-rendered with TrueType Liberation Serif (was OpenType CFF). 15 pages.
