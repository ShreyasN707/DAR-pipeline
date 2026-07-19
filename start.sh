#!/usr/bin/env bash
# Start the DAR FastAPI backend using the ml conda environment
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "Starting DAR backend on http://localhost:8000 (conda env: ml)"
conda run -n ml uvicorn main:app --host 0.0.0.0 --port 8000 --reload
