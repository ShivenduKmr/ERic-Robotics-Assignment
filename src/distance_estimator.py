import math
from dataclasses import dataclass
from typing import List, Tuple
import cv2
import numpy as np


CLASS_SPECS = {
    0: {"label": "Cone",      "height_m": 0.70},
    1: {"label": "Barrier",   "height_m": 1.00},
    2: {"label": "Stop Sign", "height_m": 0.75},
}


@dataclass
class DetectionResult:
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[int, int, int, int]
    distance_m: float
    lateral_offset_norm: float


class PinholeDistanceEstimator:
    def __init__(self, hfov_deg: float = 65.0, focal_length_px: float | None = None):
        self.hfov_deg = hfov_deg
        self.fixed_focal_length_px = focal_length_px

    def get_focal_length_px(self, img_width_px: int) -> float:
        if self.fixed_focal_length_px is not None:
            return self.fixed_focal_length_px
        return img_width_px / (2.0 * math.tan(math.radians(self.hfov_deg / 2.0)))

    def estimate_distance(self, box_height_px: float, class_id: int, img_width_px: int) -> float:
        if box_height_px <= 1.0 or class_id not in CLASS_SPECS:
            return float("inf")
        f_px = self.get_focal_length_px(img_width_px)
        real_h = CLASS_SPECS[class_id]["height_m"]
        return (real_h * f_px) / box_height_px

    @staticmethod
    def zone_color(distance_m: float) -> Tuple[int, int, int]:
        if distance_m < 1.5:
            return (0, 0, 255)
        if distance_m <= 3.5:
            return (0, 200, 255)
        return (0, 200, 0)

    def predict_and_annotate(
        self,
        frame: np.ndarray,
        model,
        conf: float = 0.45,
        imgsz: int = 640,
        device=None,
    ) -> Tuple[np.ndarray, List[DetectionResult]]:
        annotated = frame.copy()
        img_h, img_w = annotated.shape[:2]
        pred_kwargs = {"conf": conf, "imgsz": imgsz, "verbose": False}
        if device is not None:
            pred_kwargs["device"] = device
        results = model.predict(annotated, **pred_kwargs)[0]
        detections: List[DetectionResult] = []

        font_scale = max(0.5, min(img_w, img_h) / 900.0)
        thickness = max(2, int(round(font_scale * 2.5)))

        for box in results.boxes:
            cls_id = int(box.cls[0])
            if cls_id not in CLASS_SPECS:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            box_h_px = max(1, y2 - y1)
            score = float(box.conf[0])
            dist_m = self.estimate_distance(box_h_px, cls_id, img_w)

            cls_name = CLASS_SPECS[cls_id]["label"]
            label = f"{cls_name}, {dist_m:.1f}m"
            color = self.zone_color(dist_m)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            banner_bottom = max(y1, th + baseline + 8)
            banner_top = banner_bottom - th - baseline - 8
            banner_right = min(img_w, x1 + tw + 10)
            cv2.rectangle(annotated, (x1, banner_top), (banner_right, banner_bottom), color, -1)

            text_color = (0, 0, 0) if color == (0, 200, 255) else (255, 255, 255)
            cv2.putText(
                annotated,
                label,
                (x1 + 5, banner_bottom - baseline - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                text_color,
                thickness,
                cv2.LINE_AA,
            )

            center_x = (x1 + x2) / 2.0
            lateral_offset = (center_x - img_w / 2.0) / (img_w / 2.0)
            detections.append(
                DetectionResult(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=round(score, 3),
                    bbox_xyxy=(x1, y1, x2, y2),
                    distance_m=round(dist_m, 2),
                    lateral_offset_norm=round(lateral_offset, 3),
                )
            )

        return annotated, detections
