#!/usr/bin/env bash
set -euo pipefail

weights="${1:-runs/train/garbage_yolov5s_clean_server/weights/best.pt}"
device="${2:-0}"
data="${3:-data/garbage_clean.yaml}"
onnx="${weights%.pt}.onnx"

if [[ ! -f "$weights" ]]; then
  echo "Weights not found: $weights" >&2
  exit 1
fi

if [[ ! -f "$data" ]]; then
  echo "Dataset YAML not found: $data" >&2
  exit 1
fi

mkdir -p artifacts runs/benchmark

# Export a float32 ONNX model. Do not add --half here.
python export.py \
  --weights "$weights" \
  --include onnx \
  --imgsz 640 \
  --device "$device" \
  --simplify

if [[ ! -f "$onnx" ]]; then
  echo "ONNX export failed or output not found: $onnx" >&2
  exit 1
fi

# Call val.run() directly so half=False is explicit.
# This bypasses a local val.py CLI/default setting that currently makes
# the ONNX Runtime input float16 although the exported ONNX model expects float32.
run_val_fp32() {
  local model_path="$1"
  local run_name="$2"

  python - "$model_path" "$data" "$device" "$run_name" << 'PY'
import sys
from pathlib import Path

from val import run

model_path, data_path, device, run_name = sys.argv[1:]

run(
    weights=model_path,
    data=data_path,
    task="speed",
    batch_size=1,
    imgsz=640,
    device=device,
    project=Path("runs/benchmark"),
    name=run_name,
    exist_ok=True,
    half=False,
    plots=False,
)
PY
}

{
  echo "Model export and speed benchmark"
  date --iso-8601=seconds
  python -c "import platform, torch; print('Python:', platform.python_version()); print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true

  echo
  echo "PyTorch FP32, batch=1, imgsz=640"
  run_val_fp32 "$weights" "pytorch_fp32"

  echo
  echo "ONNX Runtime FP32, batch=1, imgsz=640"
  run_val_fp32 "$onnx" "onnx_fp32"
} 2>&1 | tee artifacts/benchmark_results.log

sha256sum "$weights" "$onnx" > artifacts/model_checksums.sha256
echo "Saved artifacts/benchmark_results.log and artifacts/model_checksums.sha256"
