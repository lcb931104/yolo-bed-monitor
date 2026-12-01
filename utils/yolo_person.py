from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PersonDetection:
    bbox: tuple[int, int, int, int]
    confidence: float
    mask: np.ndarray | None = None


class YoloPersonDetector:
    def __init__(self, model_name: str, confidence: float = 0.25):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required for YOLO person-assisted pose detection. "
                "Install it with: pip install ultralytics"
            ) from exc

        self.model = YOLO(model_name)
        self.model.to("cpu")
        self.confidence = confidence
        self.names = self.model.model.names

    def detect_best_person(self, image_bgr: np.ndarray) -> PersonDetection | None:
        detections = self.detect_people(image_bgr)
        if not detections:
            return None
        return max(detections, key=lambda detection: detection.confidence * _bbox_area(detection.bbox))

    def detect_person_nearest_bed(self, image_bgr: np.ndarray, bed_mask: np.ndarray | None) -> PersonDetection | None:
        detections = self.detect_people(image_bgr)
        if not detections:
            return None
        if bed_mask is None or np.count_nonzero(bed_mask > 0) == 0:
            return max(detections, key=lambda detection: detection.confidence * _bbox_area(detection.bbox))

        return max(detections, key=lambda detection: _bed_affinity_score(detection, bed_mask))

    def detect_people(self, image_bgr: np.ndarray) -> list[PersonDetection]:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        results = self.model.predict(image_rgb, conf=self.confidence, verbose=False)
        if not results:
            return []

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

        detections = []
        boxes = result.boxes
        masks = result.masks
        for idx in range(len(boxes)):
            cls_id = int(boxes.cls[idx].item()) if boxes.cls is not None else -1
            cls_name = self.names.get(cls_id, str(cls_id)) if isinstance(self.names, dict) else str(cls_id)
            if cls_name != "person":
                continue

            conf = float(boxes.conf[idx].item()) if boxes.conf is not None else 0.0
            x1, y1, x2, y2 = boxes.xyxy[idx].cpu().numpy().astype(int).tolist()
            person_mask = None
            if masks is not None and masks.data is not None and idx < len(masks.data):
                raw_mask = masks.data[idx].cpu().numpy()
                person_mask = cv2.resize(
                    (raw_mask > 0.5).astype(np.uint8) * 255,
                    (image_bgr.shape[1], image_bgr.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )

            detections.append(PersonDetection((x1, y1, x2, y2), conf, person_mask))

        return detections


def crop_with_padding(
    image_bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    padding_ratio: float = 0.18,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    height, width = image_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)
    pad_x = int(box_w * padding_ratio)
    pad_y = int(box_h * padding_ratio)

    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(width, x2 + pad_x)
    y2 = min(height, y2 + pad_y)

    return image_bgr[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)


def draw_person_detection(image_bgr: np.ndarray, detection: PersonDetection | None) -> np.ndarray:
    output = image_bgr.copy()
    if detection is None:
        return output

    if detection.mask is not None:
        mask_area = detection.mask > 0
        color = np.zeros_like(output)
        color[mask_area] = (255, 120, 0)
        output[mask_area] = cv2.addWeighted(output, 0.72, color, 0.28, 0)[mask_area]

    x1, y1, x2, y2 = detection.bbox
    cv2.rectangle(output, (x1, y1), (x2, y2), (255, 120, 0), 2)
    cv2.putText(
        output,
        f"YOLO person {detection.confidence:.2f}",
        (x1, max(24, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 120, 0),
        2,
        cv2.LINE_AA,
    )
    return output


def _bbox_area(bbox: tuple[int, int, int, int]) -> int:
    x1, y1, x2, y2 = bbox
    return max(0, x2 - x1) * max(0, y2 - y1)


def _bed_affinity_score(detection: PersonDetection, bed_mask: np.ndarray) -> float:
    binary_bed = (bed_mask > 0).astype(np.uint8)

    if detection.mask is not None:
        person_binary = detection.mask > 0
        person_area = int(np.count_nonzero(person_binary))
        if person_area > 0:
            overlap = int(np.count_nonzero(person_binary & (binary_bed > 0)))
            overlap_ratio = overlap / person_area
            if overlap > 0:
                return 1_000_000.0 + overlap_ratio * 1000.0 + detection.confidence

    x1, y1, x2, y2 = detection.bbox
    h, w = bed_mask.shape[:2]
    x1 = int(np.clip(x1, 0, w - 1))
    x2 = int(np.clip(x2, 0, w - 1))
    y1 = int(np.clip(y1, 0, h - 1))
    y2 = int(np.clip(y2, 0, h - 1))

    if x2 > x1 and y2 > y1:
        bbox_bed_pixels = int(np.count_nonzero(binary_bed[y1:y2, x1:x2]))
        bbox_area = max(1, (x2 - x1) * (y2 - y1))
        if bbox_bed_pixels > 0:
            return 500_000.0 + (bbox_bed_pixels / bbox_area) * 1000.0 + detection.confidence

    bed_distance = cv2.distanceTransform(1 - binary_bed, cv2.DIST_L2, 5)
    cx = int(np.clip((x1 + x2) / 2, 0, w - 1))
    cy = int(np.clip((y1 + y2) / 2, 0, h - 1))
    distance = float(bed_distance[cy, cx])
    return -distance + detection.confidence * 0.01
