# Object Detection & Monocular Distance Estimation for Robotics Navigation
**Author:** Shivendu Kumar

-----

Real-time detection and camera-perspective distance estimation for navigation-critical obstacles (**Cones**, **Barriers**, and **Stop Signs**), fine-tuned with **YOLO26n** and optimized for edge deployment via **ONNX**, **OpenVINO (FP16 / INT8)**, and **TensorRT (FP16)**.

---

## 1. Dataset Curation

BDD100K omits `cone` and `barrier` classes and collapses all traffic signs into a single generic label. A balanced 3-class YOLO dataset (`0: cone`, `1: barrier`, `2: stop_sign`) was curated by filtering and remapping three public datasets plus ~5% hard-negative background road images:

| Split | Cone (imgs / boxes) | Barrier (imgs / boxes) | Stop Sign (imgs / boxes) | Background Negatives | Total Images |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train (80%)** | 576 / 761 | 827 / 1,204 | 332 / 332 | 88 | **1,823** |
| **Val (10%)** | 72 / 94 | 103 / 162 | 41 / 41 | 11 | **227** |
| **Test (10%)** | 73 / 86 | 104 / 155 | 42 / 42 | 11 | **230** |

---

## 2. Model Selection & Detection Performance

**YOLO26n** (2.39M fused parameters, 5.4 GFLOPs, 5.2 MB) was fine-tuned from COCO-pretrained weights for 50 epochs (`imgsz=640`, `batch=32`, `mosaic=1.0`, `close_mosaic=10`, `scale=0.5`) on a Tesla T4 GPU.

| Split / Class | Images | Instances | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Val — All** | 227 | 297 | 0.940 | 0.932 | **0.954** | **0.787** |
| Val — `cone` | 72 | 94 | 0.958 | 0.975 | 0.994 | 0.803 |
| Val — `barrier` | 103 | 162 | 0.889 | 0.844 | 0.899 | 0.656 |
| Val — `stop_sign` | 41 | 41 | 0.971 | 0.976 | 0.970 | 0.903 |
| **Held-Out Test — All** | **230** | **283** | **0.923** | **0.908** | **0.925** | **0.767** |

![Normalized Confusion Matrix](results/training_plots/confusion_matrix_normalized.png)

---

## 3. Monocular Distance Estimation

Distance from the camera to each detected object is estimated via pinhole similar triangles using bounding-box height (avoiding horizontal foreshortening at oblique angles):

$$f_{\text{px}} = \frac{W_{\text{img}}}{2 \tan(\text{HFOV}/2)}, \qquad d = \frac{H_{\text{real}} \times f_{\text{px}}}{h_{\text{px}}}$$

* **Reference heights:** `Cone = 0.70 m`, `Barrier = 1.00 m`, `Stop Sign = 0.75 m` (octagonal plate only).
* **Assumed HFOV:** $65^\circ$ default (configurable via `--hfov`, or pass a calibrated `focal_length_px`).
* **Safety zone color coding:** Red (`< 1.5 m`), Yellow (`1.5 m – 3.5 m`), Green (`> 3.5 m`).

![Sample Distance Estimation Predictions](results/distance_grid.png)

---

## 4. Edge Optimization & Benchmarks (Before vs. After)

Benchmarked at `batch=1` across 100 pre-loaded held-out test frames (10 warmup iterations, `torch.cuda.synchronize()` on GPU). OpenVINO INT8 was calibrated via NNCF on 547 training images.

### Cloud Benchmark (Colab Intel Xeon CPU & Tesla T4 GPU)

| Variant | Size (MB) | Test mAP@50 | Test mAP@50-95 | CPU (ms) | CPU FPS | T4 GPU (ms) | T4 GPU FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch FP32 (640) *(Baseline)* | 5.20 | 0.9251 | 0.7670 | 119.6 | 8.4 | 12.4 | 80.3 |
| ONNX FP32 (640) | 9.40 | 0.9206 | 0.7587 | 90.2 | 11.1 | — | — |
| ONNX FP32 (416) | 9.31 | 0.9045 | 0.7517 | 32.6 | 30.7 | — | — |
| OpenVINO FP16 (640) | 5.06 | 0.9206 | 0.7580 | 83.5 | 12.0 | — | — |
| **OpenVINO INT8 (640)** | **3.16** | **0.9209** | **0.7438** | **76.9** | **13.0** | — | — |
| **TensorRT FP16 (640)** | 54.12 | **0.9205** | **0.7580** | — | — | **5.1** | **195.0** |

### Local Edge Benchmark (Laptop x86_64 CPU & NVIDIA GeForce GTX 1650)

| Variant | Size (MB) | Laptop CPU (ms) | Laptop CPU FPS | GTX 1650 (ms) | GTX 1650 FPS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PyTorch FP32 (640) *(Baseline)* | 5.20 | 51.9 | 19.3 | 10.6 | 94.4 |
| PyTorch FP32 (416) | 5.20 | 30.9 | 32.3 | **8.3** | **120.1** |
| ONNX FP32 (640) | 9.40 | 28.7 | 34.9 | — | — |
| ONNX FP32 (416) | 9.31 | 16.2 | 61.6 | — | — |
| OpenVINO FP16 (640) | 5.06 | 21.7 | 46.0 | — | — |
| **OpenVINO INT8 (640)** | **3.16** | **11.4** | **88.0** | — | — |

### Key Takeaways
* **OpenVINO INT8 (CPU):** **4.56x faster** on laptop CPU (`19.3` → `88.0 FPS`) and **39% smaller** (`5.20` → `3.16 MB`) with only `-0.0042` mAP@50 drop—nearly matching GTX 1650 FP32 speed without a discrete GPU.
* **TensorRT FP16 (GPU):** **2.43x faster** on Tesla T4 (`80.3` → `195.0 FPS`) with negligible accuracy loss.

---

## 5. Quick Start

```bash
pip install -r requirements.txt

# Run on image folder (GPU)
python scripts/run_demo.py --model models/best.pt --source path/to/images --device 0

# Run live webcam on CPU with OpenVINO INT8
python scripts/run_demo.py --model models/yolo26n_int8_640_openvino_model --source 0 --device cpu

# Run on video and save annotated demo
python scripts/run_demo.py --model models/best.pt --source road.mp4 --save results/demo.mp4

# Reproduce local CPU + GPU benchmark
python scripts/benchmark_local.py
```

---

## 6. Repository Structure

```text
├── configs/data.yaml               # Unified 3-class YOLO schema
├── models/                         # Fine-tuned PyTorch, ONNX, and OpenVINO (FP16/INT8) weights
├── notebooks/                      # End-to-end Colab training & export notebook
├── results/                        # Benchmark CSVs, training plots, distance estimation samples
├── scripts/
│   ├── benchmark_local.py          # Single-frame CPU & GPU latency/FPS benchmark
│   └── run_demo.py                 # Image, video, and live webcam inference pipeline
└── src/
    └── distance_estimator.py       # Modular pinhole distance estimator & annotator
```

---

## 7. Contact

* **Name:** Shivendu Kumar
* **Phone:** +91-7209151388
* **Email:** kumarshivendu47@gmail.com
* **GitHub:** [ShivenduKmr](https://github.com/ShivenduKmr)
