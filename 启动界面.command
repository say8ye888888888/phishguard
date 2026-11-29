#!/bin/bash
# macOS / Linux launcher for the PhishGuard Streamlit demo.
# Double-click on macOS, or run ./启动界面.command in a terminal.
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "Project environment not found. Create .venv first (see README.md)."
  exit 1
fi
export HF_HOME="$PWD/.cache/huggingface"
echo "Open http://127.0.0.1:8501 after the server starts."
exec .venv/bin/python -I -m streamlit run app.py \
  --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
