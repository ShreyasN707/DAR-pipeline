#!/usr/bin/env bash
# Start the DAR FastAPI backend using the ml conda environment
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Download the SAM Tiny model if it doesn't exist
SAM_URL="https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_t.pt"
MODEL_DIR="${PIPELINE_DIR:-$SCRIPT_DIR/pipeline}"
mkdir -p "$MODEL_DIR"

if [ ! -f "$MODEL_DIR/sam2.1_t.pt" ]; then
    echo "SAM model not found. Downloading sam2.1_t.pt..."
    wget -q --show-progress "$SAM_URL" -O "$MODEL_DIR/sam2.1_t.pt"
else
    echo "SAM model already exists at $MODEL_DIR/sam2.1_t.pt"
fi

if command -v conda &> /dev/null; then
    echo "Starting DAR backend on http://localhost:8000 (conda env: ml)"
    conda run -n ml uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}
else
    echo "Starting DAR backend on http://0.0.0.0:${PORT:-8000} (Render Native)"
    uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}
fi
