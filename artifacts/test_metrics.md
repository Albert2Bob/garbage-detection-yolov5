# Garbage detection final test metrics

The final YOLOv5s model was evaluated on the leakage-safe test split containing 274 images and 382 labeled
objects. Precision, recall, and F1 use the shared confidence threshold 0.237237 that maximizes the mean F1 score.
AP metrics use predictions retained from the standard low-confidence evaluation path.

## Overall results

| Precision | Recall |     F1 | mAP@0.5 | mAP@0.5:0.95 |
| --------: | -----: | -----: | ------: | -----------: |
|    82.13% | 84.50% | 83.07% |  89.84% |       61.03% |

## Per-class results

| Class           | Targets | Precision | Recall |     F1 | AP@0.5 | AP@0.5:0.95 |
| --------------- | ------: | --------: | -----: | -----: | -----: | ----------: |
| Recyclable      |     160 |    87.52% | 83.13% | 85.26% | 89.52% |      60.30% |
| Hazardous waste |      74 |    86.52% | 93.24% | 89.75% | 95.00% |      68.88% |
| Kitchen waste   |      81 |    83.48% | 76.54% | 79.86% | 88.06% |      53.44% |
| Other waste     |      67 |    70.99% | 85.07% | 77.40% | 86.80% |      61.52% |

Hazardous waste performs best. Kitchen waste has the lowest recall and AP@0.5:0.95, while other waste has the
lowest precision; these are the main classes to inspect during failure analysis.

## Model selection and provenance

- Best validation epoch: 96 using zero-based indexing (the 97th training epoch).
- Best validation mAP@0.5: 83.74%; mAP@0.5:0.95: 57.20%.
- Model: `runs/train/garbage_yolov5s_clean_server/weights/best.pt` (14,405,423 bytes).
- Model SHA-256: `6E9B77868F16B0C5BA7D86EABE14F44CF4BDC3CBA3F20EC614A31DA961EC7052`.
- Dataset configuration: `data/garbage_clean.yaml`.
- Test manifest SHA-256: `7E2812777FB8717C3809AF20ECCC51F1FFC91E9C90DBB4F2ED7B84FED75460AE`.
- Code commit used for the project snapshot: `69c10507c201ab00d96d77fdd42489f2e31e90ca`.

The metrics were recomputed from all 274 saved prediction files with the same class-aware IoU matching, IoU
thresholds 0.50:0.05:0.95, confidence interpolation, and 101-point AP integration used by this repository. The
recomputed mAP@0.5 (0.8984) and best-F1 threshold (0.2372) match the generated PR and F1 plots.
