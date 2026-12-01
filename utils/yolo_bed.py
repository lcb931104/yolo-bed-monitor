import cv2
import numpy as np


class YoloBedDetector:
    def __init__(self, model_name: str, confidence: float = 0.20):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required for YOLO bed-assisted U-Net segmentation. "
                "Install it with: pip install ultralytics==8.4.22"
            ) from exc

        self.model = YOLO(model_name)
        self.model.to("cpu")
        self.confidence = confidence
        self.names = self.model.model.names

    def detect_best_bed(self, image_bgr: np.ndarray) -> tuple[int, int, int, int] | None:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        results = self.model.predict(image_rgb, conf=self.confidence, verbose=False)
        if not results:
            return None

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return None

        best_box = None
        best_score = -1.0
        for idx in range(len(result.boxes)):
            cls_id = int(result.boxes.cls[idx].item()) if result.boxes.cls is not None else -1
            cls_name = self.names.get(cls_id, str(cls_id)) if isinstance(self.names, dict) else str(cls_id)
            if cls_name != "bed":
                continue

            conf = float(result.boxes.conf[idx].item()) if result.boxes.conf is not None else 0.0
            x1, y1, x2, y2 = result.boxes.xyxy[idx].cpu().numpy().astype(int).tolist()
            area = max(0, x2 - x1) * max(0, y2 - y1)
            score = conf * max(area, 1)
            if score > best_score:
                best_score = score
                best_box = (x1, y1, x2, y2)

        return best_box


def expand_box(
    bbox: tuple[int, int, int, int] | None,
    image_shape,
    padding_ratio: float = 0.12,
) -> tuple[int, int, int, int] | None:
    if bbox is None:
        return None

    height, width = image_shape[:2]
    x1, y1, x2, y2 = bbox
    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)
    pad_x = int(box_w * padding_ratio)
    pad_y = int(box_h * padding_ratio)

    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(width, x2 + pad_x),
        min(height, y2 + pad_y),
    )


def draw_bed_roi(image_bgr: np.ndarray, bbox: tuple[int, int, int, int] | None) -> np.ndarray:
    output = image_bgr.copy()
    if bbox is None:
        return output

    x1, y1, x2, y2 = bbox
    cv2.rectangle(output, (x1, y1), (x2, y2), (180, 0, 255), 2)
    cv2.putText(
        output,
        "YOLO bed ROI",
        (x1, max(24, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (180, 0, 255),
        2,
        cv2.LINE_AA,
    )
    return output
