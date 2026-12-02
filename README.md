# PhishGuard 运行说明

项目资料见 [Proposal](docs/proposal/COMP7607_Phishing_Email_Project_Proposal.pdf)、[贡献清单](docs/report/contribution_list.md)、[演示截图](docs/demo/) 和 [演示录屏](docs/demo/record.mp4)（约 5 分钟，Git LFS）。
实验文档包括 [数据审计](docs/experiments/DATA_AUDIT.md)、[错例分析](docs/experiments/ERROR_ANALYSIS.md)、[全部误判人工复查](docs/experiments/MANUAL_REVIEW.md)、[TF-IDF 特征对照](docs/experiments/FEATURE_ANALYSIS.md)、[输入长度消融](docs/experiments/LENGTH_ABLATION.md)、[训练与调参成本](docs/experiments/TRAINING_COST.md) 及 [校准与工作点](docs/experiments/OPERATING_POINTS.md)。英文最终报告的 LaTeX 源文件在 [docs/report/latex](docs/report/latex/)；从干净 clone 复现的完整步骤见 [REPRODUCE.md](docs/REPRODUCE.md)。

## 1. 打开项目文件夹

打开项目文件夹，确认能看到 `app.py` 和 `启动界面.bat`。

数据、模型和预测文件用 Git LFS 存储。新 clone 前先执行 `git lfs install`；如果 `artifacts/svm.joblib` 只有约 130 字节，说明拿到的是指针文件，请在项目文件夹中执行 `git lfs pull`。

本机已配置好环境，可直接进行第 2 步。如果是首次在其他电脑运行，请先安装 Python 3.12，在项目文件夹中打开终端，执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-transformer.txt
```

## 2. 启动界面

双击 `启动界面.bat`。

也可以在项目文件夹的终端中执行以下命令，两种方式选一种即可：

```powershell
.\.venv\Scripts\python.exe -I -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

## 3. 打开页面

等终端显示服务地址后，在浏览器打开：

[http://127.0.0.1:8501](http://127.0.0.1:8501)

使用期间保持终端窗口运行；关闭窗口后，本地页面将无法继续访问。模型已训练好，无需重新训练。

## 4. 更新统一推理效率结果

在项目文件夹中运行以下命令；不需要重新训练模型：

```bash
# macOS / Linux
.venv/bin/python benchmark.py

# Windows
.venv\Scripts\python.exe benchmark.py
```

脚本在固定测试集上使用 CPU、相同批量和线程数，对三个模型预热后各重复测量三次。完整推理包含 TF-IDF 转换或 DistilBERT 分词；模型加载单独计时。结果写入 `artifacts/benchmark.json`，在“实验看板”的“统一推理效率”区域显示。可用 `--batch-size`、`--repeats`、`--threads` 调整设置；不同设置或机器的耗时不宜直接比较。

## 5. 更新错误分析

模型预测文件更新后，在项目文件夹中运行：

```bash
# macOS / Linux
.venv/bin/python error_analysis.py

# Windows
.venv\Scripts\python.exe error_analysis.py
```

脚本根据固定测试集的三模型预测统计共同和独有错判，并以可复查的文本规则标记短邮件、链接、紧急措辞、账户词、引用格式和超过 DistilBERT 输入长度的邮件。结果写入 `artifacts/error_analysis.json`，在“错误案例”页显示并支持筛选、下载。特征可重叠，只用于描述和挑选人工检查样本，不能解释模型的决策原因。

## 6. 更新 TF-IDF 特征对照

传统模型或固定数据划分更新后，在项目文件夹中运行：

```bash
# macOS / Linux
.venv/bin/python feature_analysis.py

# Windows
.venv\Scripts\python.exe feature_analysis.py
```

脚本使用原先选出的 `C`，只将 TF-IDF 从 unigram+bigram 改为 unigram-only，比较两种设置在同一验证集上的钓鱼类 F1。已保存的主模型会重新计算验证集 F1 以核对结果；不会覆盖模型或使用测试集调参。结果与两种表示的最高权重词项保存在 `artifacts/feature_analysis.json`，由“实验看板”读取。权重不是概率或因果解释。

## 7. macOS / Linux 运行

首次运行先建环境（已提交的 `artifacts/distilbert` 是训练好的权重，可直接加载，无需重新训练）：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-transformer.txt
```

启动（也可以直接双击 `启动界面.command`）：

```bash
HF_HOME="$PWD/.cache/huggingface" .venv/bin/python -I -m streamlit run app.py \
  --server.address 127.0.0.1 --server.port 8501
```

## 8. 输入长度消融（验证集）

`train_transformer.py` 支持把实验输出写到独立目录，不覆盖已部署模型与已保存的测试结果：

```bash
.venv/bin/python download_pretrained.py
.venv/bin/python train_transformer.py --model .cache/distilbert-base-uncased \
  --lengths 128 256 --epochs 2 --batch-size 32 --threads 6 --bf16 \
  --out .cache/exp/length-ablation --no-deploy
```

- `--out` 指定输出目录；`--no-deploy` 只在该目录写模型、`ablation.json` 与测试集预测，不替换 `artifacts/distilbert`、`results.json` 或 `predictions.csv`。
- 除 `max_length` 外，数据划分、随机种子、学习率、批大小与训练轮数保持不变；两行结果在同一台机器上产生，训练耗时可直接比较。`--seed` 可改变随机种子做重复实验。
- 跑完后用下面的命令整理产物（可带多个 `--extra-run` 汇总不同种子）：

```bash
.venv/bin/python collect_ablation.py --run .cache/exp/length-ablation \
  --extra-run .cache/exp/seed-43 .cache/exp/seed-44
```

  完整的实验记录、每个种子的结果与讨论见 [输入长度消融](docs/experiments/LENGTH_ABLATION.md)。脚本写入 `artifacts/length_ablation.json`、`artifacts/length_ablation_run.json`、`artifacts/transformer-run/history-*.json` 与 `artifacts/length_<长度>_test_predictions.csv`；“实验看板”的输入长度消融区域会显示 128 与 256 两行，有多个种子时再显示均值与标准差。

## 9. 实验看板的统计不确定性

“实验看板”新增“统计不确定性”区域：固定测试集上的百分位 bootstrap（2,000 次重采样）给出各模型 Phishing F1 的 95% 置信区间，并对两两模型做精确 McNemar 检验。两者都只读取 `artifacts/predictions.csv`，不重新推理；结论比单一 F1 点估计更可复核。置信区间与检验未做多重比较校正。
## 10. 单元测试

```bash
.venv/bin/python -m pip install -r requirements-tests.txt   # 轻量依赖
.venv/bin/python -m pytest tests -q
```

GitHub Actions 的 `.github/workflows/tests.yml` 在每次 push 与 PR 时运行同一组单元测试；`verify.py` 仍是覆盖三个页面交互的端到端检查，需要完整模型产物。

## 11. 校准与工作点

SVM 与 LR 的 `decision_function` 是间隔值，不是概率。`calibration.py` 在验证集上做 Platt 校准，并按目标误报率（默认 0.5% / 1% / 2%）在验证集上选阈值，然后只在测试集上报告：

```bash
.venv/bin/python calibration.py            # 默认目标 FPR 0.5% 1% 2%
.venv/bin/python calibration.py --targets 0.002 0.005 0.01
```

结果写入 `artifacts/calibration.json`（Brier、ECE、校准曲线、每个工作点的阈值/召回/精确率/实际 FPR），由“实验看板”的“校准与工作点”区域读取。阈值与校参数都不使用测试集。

## 12. 演示前验收清单

自动化部分：`pytest tests -q`（9 个用例）、`python verify.py`（三个页面 + 三模型推理）与 `python demo_check.py`（用无头 Chrome 检查下面全部各项）。下列各项已于 2026-12-02 在浏览器中逐项核对通过（`demo_check.py` 也会自动检查同样的内容）；演示前换机器时建议再过一遍：

- [x] 邮件检测：点「填入可疑示例」→「开始分析」，出现「疑似钓鱼邮件」与响应耗时；切到 DistilBERT 再跑一次。
- [x] 边界：粘贴超过 200,000 字符的文本 → 提示「邮件过长」；粘贴纯中文 → 出现英文适用范围的警告，但仍给出预测；清空输入 → 按钮变灰。
- [x] 批量检测：上传含 `body` 列的 CSV，选择正文列 →「批量分析」→ 结果表出现，且「下载预测结果 CSV」下载的文件包含原列 + `prediction` 列。
- [x] 批量边界：上传 2,400 行 CSV → 提示「共 2000 行」；上传只有表头没有数据行的 CSV → 提示「CSV 中没有数据行」。
- [x] 实验看板：六块区域都在（模型表现 / 统计不确定性 / 校准与工作点 / TF-IDF 特征对照 / 统一推理效率 / 输入长度消融），其中消融区显示 128 与 256 两行、多种子均值与测试集均值。
- [x] 错误案例：筛选「三模型均错」得到 14 条，展开样本能看到纯文本内容。
