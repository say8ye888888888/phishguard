# PhishGuard 运行说明

## 1. 打开项目文件夹

打开 `phishguard` 文件夹，确认能看到 `app.py` 和 `启动界面.bat`。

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
