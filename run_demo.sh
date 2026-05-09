#!/usr/bin/env bash
# PipelineShield AI - one-line demo launcher
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if ! python3 -c "import streamlit" >/dev/null 2>&1; then
  echo "[setup] installing python deps..."
  pip install -r requirements.txt
fi

echo "[run] launching Streamlit dashboard at http://localhost:8501"
exec streamlit run app/dashboard.py
