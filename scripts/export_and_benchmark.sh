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

mkdir -p artifacts runs/benchmark

python export.py \
  --weights "$weights" \
  --include onnx \
  --imgsz 640 \
  --device "$device" \
  --simplify

{
  echo "Model export and speed benchmark"
  date --iso-8601=seconds
  python -c "import platform, torch; print('Python:', platform.python_version()); print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
  echo
  echo "PyTorch FP32, batch=1, imgsz=640"
  python val.py \
    --weights "$weights" \
    --data "$data" \
    --task speed \
    --batch-size 1 \
    --imgsz 640 \
    --device "$device" \
    --project runs/benchmark \
    --name pytorch \
    --exist-ok
  echo
  echo "ONNX, batch=1, imgsz=640"
  python val.py \
    --weights "$onnx" \
    --data "$data" \
    --task speed \
    --batch-size 1 \
    --imgsz 640 \
    --device "$device" \
    --project runs/benchmark \
    --name onnx \
    --exist-ok
} 2>&1 | tee artifacts/benchmark_results.log

sha256sum "$weights" "$onnx" > artifacts/model_checksums.sha256
echo "Saved artifacts/benchmark_results.log and artifacts/model_checksums.sha256"
