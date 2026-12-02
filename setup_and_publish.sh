#!/usr/bin/env bash
# One-command pipeline: venv -> install -> sample data -> tests -> git -> (optional) GitHub push
# Usage:  bash setup_and_publish.sh                # local setup + tests only
#         bash setup_and_publish.sh <github-repo-url>   # also commit and push
set -euo pipefail

echo "==> Creating virtual environment"
python3 -m venv .venv
source .venv/bin/activate 2>/dev/null || source .venv/Scripts/activate

echo "==> Installing dependencies"
pip install -q --upgrade pip
pip install -q -r requirements.txt pytest

echo "==> Generating sample data"
python make_sample_data.py

echo "==> Running tests"
pytest -q

if [ "${1:-}" != "" ]; then
  REPO_URL="$1"
  echo "==> Publishing to $REPO_URL"
  [ -d .git ] || git init -b main
  git add .
  git commit -m "Automated EDA Report Generator" || echo "Nothing new to commit"
  git remote remove origin 2>/dev/null || true
  git remote add origin "$REPO_URL"
  git push -u origin main
fi

echo ""
echo "Done. Start the app with:  source .venv/bin/activate && streamlit run app.py"
