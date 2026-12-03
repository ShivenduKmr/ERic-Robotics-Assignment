import platform
import time
from pathlib import Path
import cv2
import pandas as pd
import torch
from ultralytics import YOLO

MODELS_DIR, FRAMES_DIR = Path("models"), Path("bench_frames")
OUT_CSV = Path("results/local_benchmark.csv")
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

frames = [cv2.imread(str(p)) for p in sorted(FRAMES_DIR.glob("*"))]
frames = [f for f in frames if f is not None][:100]
assert frames, f"No images in {FRAMES_DIR.resolve()}"

gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None"
print(f"OS: {platform.system()} | CPU: {platform.processor()} | GPU: {gpu_name} | Frames: {len(frames)}")


def size_mb(p: Path) -> float:
    return (p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())) / 1048576


def bench(path: Path, imgsz: int, device, warmup: int = 10):
    model = YOLO(str(path), task="detect")
    is_gpu = (device != "cpu") and torch.cuda.is_available()
    for i in range(warmup):
        model.predict(frames[i % len(frames)], imgsz=imgsz, device=device, verbose=False)
    if is_gpu:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for f in frames:
        model.predict(f, imgsz=imgsz, device=device, verbose=False)
    if is_gpu:
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return (dt / len(frames)) * 1000.0, len(frames) / dt


candidates = [
    ("PyTorch FP32 (640)",  MODELS_DIR / "best.pt",                           640, ["cpu", 0]),
    ("PyTorch FP32 (416)",  MODELS_DIR / "best.pt",                           416, ["cpu", 0]),
    ("ONNX FP32 (640)",     MODELS_DIR / "yolo26n_fp32_640.onnx",             640, ["cpu"]),
    ("ONNX FP32 (416)",     MODELS_DIR / "yolo26n_fp32_416.onnx",             416, ["cpu"]),
    ("OpenVINO FP16 (640)", MODELS_DIR / "yolo26n_fp16_640_openvino_model",   640, ["cpu"]),
    ("OpenVINO INT8 (640)", MODELS_DIR / "yolo26n_int8_640_openvino_model",   640, ["cpu"]),
]

rows = []
for label, path, imgsz, devices in candidates:
    if not path.exists():
        continue
    c_ms, c_fps = bench(path, imgsz, "cpu") if "cpu" in devices else (None, None)
    g_ms, g_fps = bench(path, imgsz, 0) if (0 in devices and torch.cuda.is_available()) else (None, None)
    rows.append({
        "Variant": label,
        "Size (MB)": round(size_mb(path), 2),
        "CPU (ms)": round(c_ms, 1) if c_ms else "-",
        "CPU FPS": round(c_fps, 1) if c_fps else "-",
        "GTX 1650 (ms)": round(g_ms, 1) if g_ms else "-",
        "GTX 1650 FPS": round(g_fps, 1) if g_fps else "-",
    })

df = pd.DataFrame(rows)
print(df.to_markdown(index=False))
df.to_csv(OUT_CSV, index=False)
