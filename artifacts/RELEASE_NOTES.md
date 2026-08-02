# WasteLens YOLOv5s model

Four-class garbage object detector trained on the leakage-safe dataset split.

## Assets

| File        | Format    |     Size | SHA-256                                                            |
| ----------- | --------- | -------: | ------------------------------------------------------------------ |
| `best.pt`   | PyTorch   | 14.41 MB | `6E9B77868F16B0C5BA7D86EABE14F44CF4BDC3CBA3F20EC614A31DA961EC7052` |
| `best.onnx` | ONNX FP32 | 28.56 MB | `36A5F8E5806E96BEB3FF0A1436893B1BBFA75B8D90061C089E2DF03E8EBF0994` |

Input size: 640 x 640. Class order:

1. `recyclable`
2. `hazardous_waste`
3. `kitchen_waste`
4. `other_waste`

## Independent test results

- Precision: 82.13%
- Recall: 84.50%
- F1: 83.07% at confidence 0.237
- mAP@0.5: 89.84%
- mAP@0.5:0.95: 61.03%

## RTX 4090 speed benchmark

FP32, batch size 1, image size 640:

- PyTorch: 5.2 ms inference (192.3 FPS), 6.4 ms end-to-end.
- ONNX Runtime: 4.1 ms inference (243.9 FPS), 5.6 ms end-to-end.
- ONNX inference speedup: 1.27x with unchanged validation mAP@0.5:0.95 at displayed precision.

The repository and model are provided under AGPL-3.0. Dataset licensing must be verified separately before public
redistribution.
