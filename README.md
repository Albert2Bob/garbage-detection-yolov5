# WasteLens：基于 YOLOv5s 的垃圾目标检测系统

> 从数据清洗、防泄漏划分、迁移学习、独立测试，到浏览器交互演示和 ONNX 导出的完整目标检测项目。

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-YOLOv5-EE4C2C)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-AGPL--3.0-blue)](LICENSE)

![测试集预测示例](assets/test_predictions.jpg)

## 项目概览

本项目面向真实垃圾图片中的多目标识别，将目标检测结果划分为四类：可回收物、有害垃圾、厨余垃圾和
其他垃圾。模型采用预训练 YOLOv5s，在去重并防止近重复样本跨集合泄漏的数据上训练 100 轮。

核心结果：

| Test images | Targets | Precision | Recall |     F1 |    mAP@0.5 | mAP@0.5:0.95 |
| ----------: | ------: | --------: | -----: | -----: | ---------: | -----------: |
|         274 |     382 |    82.13% | 84.50% | 83.07% | **89.84%** |   **61.03%** |

- 最佳平均 F1 对应置信度阈值为 `0.237`，演示系统默认使用 `0.24`。
- 有害垃圾 AP@0.5 最高，为 95.00%。
- 厨余垃圾的 Recall 和 AP@0.5:0.95 最低，是后续改进重点。
- 完整机器可读指标、分类别结果和哈希见 [test_metrics.json](artifacts/test_metrics.json)。

## 数据与防泄漏划分

原始数据包含 2,743 张图片。处理流程删除 4 张字节级重复图片，并将检测到的 12 条高相似关联绑定到
同一个 split，避免相同或近似图片同时进入训练集和测试集。

| Split      | Images | Instances | Recyclable | Hazardous | Kitchen | Other |
| ---------- | -----: | --------: | ---------: | --------: | ------: | ----: |
| Train      |  2,191 |     3,136 |      1,276 |       646 |     664 |   550 |
| Validation |    274 |       401 |        170 |        77 |      89 |    65 |
| Test       |    274 |       382 |        160 |        74 |      81 |    67 |

划分脚本固定随机种子 42，并同时约束图片数量、类别实例分布和相似图分组：

```bash
python split_dataset.py \
  --source /path/to/garbage_yolo/raw \
  --output datasets/garbage_yolo_clean
```

生成的 `split_report.json`、`duplicates.csv` 和三个 manifest 可用于复核与复现实验。原始图片与生成数据
默认不提交到 GitHub，请在公开项目中说明数据来源和使用许可。

## 训练与评估

```bash
python train.py \
  --weights yolov5s.pt \
  --data data/garbage_clean.yaml \
  --epochs 100 \
  --batch-size 32 \
  --imgsz 640 \
  --device 0 \
  --workers 8 \
  --seed 42 \
  --project runs/train \
  --name garbage_yolov5s_clean_server
```

最终测试只使用 `best.pt` 和独立 test split：

```bash
python val.py \
  --weights runs/train/garbage_yolov5s_clean_server/weights/best.pt \
  --data data/garbage_clean.yaml \
  --task test \
  --imgsz 640 \
  --batch-size 32 \
  --device 0 \
  --verbose \
  --save-txt \
  --save-conf \
  --project runs/test \
  --name garbage_yolov5s_clean_final
```

| 训练过程                                 | Test PR 曲线                         |
| ---------------------------------------- | ------------------------------------ |
| ![训练曲线](assets/training_results.png) | ![PR 曲线](assets/test_pr_curve.png) |

| Test F1 曲线                         | Test 混淆矩阵                                 |
| ------------------------------------ | --------------------------------------------- |
| ![F1 曲线](assets/test_f1_curve.png) | ![混淆矩阵](assets/test_confusion_matrix.png) |

## Web 演示

Web 演示复用仓库已有的 Flask API 和本地 PyTorch Hub `AutoShape` 推理，不上传图片到第三方服务。界面支持
拖拽上传、阈值调节、检测框绘制和结果明细表。

```bash
pip install -r requirements-demo.txt

python utils/flask_rest_api/restapi.py \
  --weights runs/train/garbage_yolov5s_clean_server/weights/best.pt \
  --model-name garbage_yolov5s \
  --device 0 \
  --host 0.0.0.0 \
  --port 5000
```

在本机访问 `http://127.0.0.1:5000`。远程服务器使用 `0.0.0.0` 时，应通过安全组、防火墙或反向代理限制
访问；API 也支持通过 `API_KEY` 环境变量开启请求认证。

## ONNX 导出与速度测试

安装导出和运行依赖：

```bash
pip install onnx onnxslim onnxruntime-gpu
```

一条命令导出 ONNX，并在相同硬件、`batch=1`、`imgsz=640` 条件下对 PyTorch 与 ONNX 进行测试：

```bash
bash scripts/export_and_benchmark.sh \
  runs/train/garbage_yolov5s_clean_server/weights/best.pt \
  0 \
  data/garbage_clean.yaml
```

脚本复用 `export.py` 和 `val.py --task speed`，输出：

- `best.onnx`
- `artifacts/benchmark_results.log`
- `artifacts/model_checksums.sha256`
- `runs/benchmark/pytorch_fp32` 与 `runs/benchmark/onnx_fp32`

实测环境为单张 NVIDIA GeForce RTX 4090、CUDA 13.0、PyTorch 2.12.1，输入尺寸 640、batch size 1、
FP32。速度评估使用 274 张 validation 图片；测试集精度仍以上文独立 test 结果为准。

| Backend           | Model size | mAP@0.5 | mAP@0.5:0.95 | Preprocess |  Inference |    NMS | End-to-end | Inference FPS |
| ----------------- | ---------: | ------: | -----------: | ---------: | ---------: | -----: | ---------: | ------------: |
| PyTorch FP32      |   14.41 MB |   83.9% |        56.7% |     0.2 ms |     5.2 ms | 1.0 ms |     6.4 ms |         192.3 |
| ONNX Runtime FP32 |   28.56 MB |   83.9% |        56.7% |     0.3 ms | **4.1 ms** | 1.2 ms | **5.6 ms** |     **243.9** |

ONNX 相比 PyTorch 的纯推理延迟降低约 21.2%，速度提升 1.27 倍；包含预处理和 NMS 的整体流水线提升
1.14 倍，同时保持相同的总体 mAP@0.5 和 mAP@0.5:0.95。完整环境、原始数字和哈希见
[benchmark_results.json](artifacts/benchmark_results.json) 与
[model_checksums.sha256](artifacts/model_checksums.sha256)。速度只能和具体硬件、精度、batch size 一起
报告，请勿把 RTX 4090 上的结果写成通用模型速度。

## 项目结构

```text
.
├── artifacts/                         # 固化指标与基准日志
├── assets/                            # README 展示图片
├── data/garbage_clean.yaml            # 可移植数据配置
├── datasets/garbage_yolo_clean/       # 本地生成数据，不提交 Git
├── scripts/export_and_benchmark.sh    # ONNX 导出与速度测试
├── split_dataset.py                   # 去重和防泄漏划分
├── utils/flask_rest_api/              # REST API 与 Web 演示
├── train.py / val.py / detect.py      # YOLOv5 训练、评估、推理入口
└── export.py                          # 多格式导出入口
```

## 致谢与许可

本项目基于 [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5) 开发，代码遵循仓库中的
[AGPL-3.0 License](LICENSE)。公开数据和模型前，请同时确认原始垃圾数据集的授权条件。
