import argparse
import sys
import time
from pathlib import Path
import cv2
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from distance_estimator import PinholeDistanceEstimator


def main():
    parser = argparse.ArgumentParser(description="Robotics navigation detection + distance estimation")
    parser.add_argument("--model", default="models/best.pt", help="Path to .pt, .onnx, or *_openvino_model folder")
    parser.add_argument("--source", default="bench_frames", help="0 for webcam, video .mp4, or image folder")
    parser.add_argument("--device", default="0", help="0 for GPU, cpu for CPU")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument("--hfov", type=float, default=65.0, help="Camera horizontal FOV in degrees")
    parser.add_argument("--save", default="", help="Optional output video path (e.g., results/demo.mp4)")
    args = parser.parse_args()

    device = 0 if args.device == "0" else args.device
    if args.model.endswith(".onnx") or args.model.endswith("_openvino_model"):
        device = "cpu"

    model = YOLO(args.model, task="detect")
    estimator = PinholeDistanceEstimator(hfov_deg=args.hfov)

    src_path = Path(args.source)
    if src_path.is_dir():
        out_dir = Path("results/local_preds")
        out_dir.mkdir(parents=True, exist_ok=True)
        imgs = sorted(p for p in src_path.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})[:20]
        for img_p in imgs:
            frame = cv2.imread(str(img_p))
            if frame is None:
                continue
            annotated, _ = estimator.predict_and_annotate(
                frame, model, conf=args.conf, imgsz=args.imgsz, device=device
            )
            cv2.imwrite(str(out_dir / img_p.name), annotated)
        print(f"Saved {len(imgs)} annotated frames to {out_dir}")
        return

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    assert cap.isOpened(), f"Could not open source: {args.source}"

    writer = None
    if args.save:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))

    fps_smooth = 0.0
    print("Running live inference... Press q to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        annotated, dets = estimator.predict_and_annotate(
            frame, model, conf=args.conf, imgsz=args.imgsz, device=device
        )
        fps = 1.0 / max(1e-6, time.perf_counter() - t0)
        fps_smooth = fps if fps_smooth == 0 else 0.9 * fps_smooth + 0.1 * fps

        cv2.putText(
            annotated,
            f"FPS: {fps_smooth:.1f} | Objects: {len(dets)}",
            (12, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        if writer:
            writer.write(annotated)
        cv2.imshow("Robotics Navigation Perception", annotated)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
