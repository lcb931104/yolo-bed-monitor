from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

RISK_LIMB_CONNECTIONS = (
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (LEFT_SHOULDER, LEFT_ELBOW),
    (LEFT_ELBOW, LEFT_WRIST),
    (RIGHT_SHOULDER, RIGHT_ELBOW),
    (RIGHT_ELBOW, RIGHT_WRIST),
    (LEFT_SHOULDER, LEFT_HIP),
    (RIGHT_SHOULDER, RIGHT_HIP),
    (LEFT_HIP, RIGHT_HIP),
    (LEFT_HIP, LEFT_KNEE),
    (LEFT_KNEE, LEFT_ANKLE),
    (RIGHT_HIP, RIGHT_KNEE),
    (RIGHT_KNEE, RIGHT_ANKLE),
)


def has_valid_bed_mask(mask: np.ndarray, min_area_ratio: float = 0.02) -> bool:
    if mask is None or mask.size == 0:
        return False
    bed_pixels = int(np.count_nonzero(mask > 0))
    total_pixels = int(mask.shape[0] * mask.shape[1])
    return total_pixels > 0 and (bed_pixels / total_pixels) >= min_area_ratio


@dataclass
class RiskResult:
    level: str
    score: int
    reasons: list[str]
    metrics: dict


def assess_bed_exit_risk(mask: np.ndarray, pose_results, image_shape) -> RiskResult:
    height, width = image_shape[:2]
    landmarks = _extract_landmarks(pose_results, width, height)

    if not landmarks:
        return RiskResult(
            level="UNKNOWN",
            score=0,
            reasons=["No person pose detected."],
            metrics={},
        )

    bed_angle = _bed_angle(mask)
    if bed_angle is None:
        return RiskResult(
            level="UNKNOWN",
            score=0,
            reasons=["No bed mask detected."],
            metrics={},
        )

    score = 0
    reasons = []
    min_score = 0

    torso_points = [
        LEFT_SHOULDER,
        RIGHT_SHOULDER,
        LEFT_ELBOW,
        RIGHT_ELBOW,
        LEFT_WRIST,
        RIGHT_WRIST,
        LEFT_HIP,
        RIGHT_HIP,
        LEFT_KNEE,
        RIGHT_KNEE,
        LEFT_ANKLE,
        RIGHT_ANKLE,
    ]
    visible_points = [idx for idx in torso_points if idx in landmarks]
    on_bed_count = sum(_point_on_mask(mask, landmarks[idx]) for idx in visible_points)
    overlap_ratio = on_bed_count / max(len(visible_points), 1)

    if overlap_ratio < 0.45:
        score += 3
        reasons.append("Most body landmarks are outside the bed mask.")
    elif overlap_ratio < 0.70:
        score += 2
        reasons.append("Some body landmarks are outside the bed mask.")
    else:
        reasons.append("Most body landmarks are still on the bed mask.")

    hip_center = _midpoint(landmarks.get(LEFT_HIP), landmarks.get(RIGHT_HIP))
    shoulder_center = _midpoint(landmarks.get(LEFT_SHOULDER), landmarks.get(RIGHT_SHOULDER))
    knee_points = [landmarks[idx] for idx in (LEFT_KNEE, RIGHT_KNEE) if idx in landmarks]
    ankle_points = [landmarks[idx] for idx in (LEFT_ANKLE, RIGHT_ANKLE) if idx in landmarks]
    limb_points = [
        landmarks[idx]
        for idx in (
            LEFT_SHOULDER,
            RIGHT_SHOULDER,
            LEFT_ELBOW,
            RIGHT_ELBOW,
            LEFT_WRIST,
            RIGHT_WRIST,
            LEFT_HIP,
            RIGHT_HIP,
            LEFT_KNEE,
            RIGHT_KNEE,
            LEFT_ANKLE,
            RIGHT_ANKLE,
        )
        if idx in landmarks
    ]

    if hip_center is not None and not _point_on_mask(mask, hip_center):
        score += 3
        reasons.append("Hip center is outside the bed mask.")

    outside_legs = sum(not _point_on_mask(mask, point) for point in knee_points + ankle_points)
    if outside_legs >= 3:
        score += 3
        reasons.append("Most knee/ankle landmarks are outside the bed mask.")
    elif outside_legs >= 1:
        score += 2
        min_score = max(min_score, 3)
        reasons.append("At least one knee/ankle landmark is outside the bed mask.")

    outside_limbs = sum(not _point_on_mask(mask, point) for point in limb_points)
    if outside_limbs >= 1:
        min_score = max(min_score, 3)
        reasons.append("At least one limb landmark is outside the bed mask.")
    if outside_limbs >= 4:
        score += 2
        reasons.append("Several limb landmarks are outside the bed mask.")

    outside_segments = _count_limb_segments_outside_bed(mask, landmarks)
    if outside_segments >= 1:
        min_score = max(min_score, 3)
        reasons.append("At least one skeleton limb segment extends outside the bed mask.")
    if outside_segments >= 3:
        score += 2
        reasons.append("Several skeleton limb segments extend outside the bed mask.")

    com = _estimate_com(landmarks)
    if com is not None:
        com_on_bed = _point_on_mask(mask, com)
        edge_distance = _distance_to_bed_edge(mask, com)
        near_edge_threshold = 0.12 * max(width, height)

        if not com_on_bed:
            score += 3
            reasons.append("Estimated body center is outside the bed mask.")
        elif edge_distance is not None and edge_distance < near_edge_threshold:
            score += 1
            reasons.append("Estimated body center is close to the bed edge.")

    torso_angle = None
    torso_bed_angle_diff = None
    if shoulder_center is not None and hip_center is not None:
        torso_angle = _line_angle(hip_center, shoulder_center)
        torso_bed_angle_diff = _angle_difference(torso_angle, bed_angle)
        shoulder_above_hip = shoulder_center[1] < hip_center[1] - 0.08 * height

        if shoulder_above_hip:
            score += 1
            reasons.append("Shoulders are much higher than hips, suggesting sitting up.")

        if torso_bed_angle_diff > 55:
            score += 1
            reasons.append("Torso angle is far from the bed direction.")

    score = max(score, min_score)

    if score >= 6:
        level = "HIGH"
    elif score >= 3:
        level = "MEDIUM"
    else:
        level = "LOW"

    return RiskResult(
        level=level,
        score=score,
        reasons=reasons,
        metrics={
            "person_bed_overlap": round(overlap_ratio, 3),
            "outside_limb_points": outside_limbs,
            "outside_limb_segments": outside_segments,
            "outside_leg_points": outside_legs,
            "torso_angle": None if torso_angle is None else round(torso_angle, 1),
            "torso_bed_angle_diff": None
            if torso_bed_angle_diff is None
            else round(torso_bed_angle_diff, 1),
            "com": com,
            "hip_center": hip_center,
            "shoulder_center": shoulder_center,
            "bed_angle": bed_angle,
        },
    )


def draw_risk_overlay(image_bgr: np.ndarray, mask: np.ndarray, risk: RiskResult) -> np.ndarray:
    output = image_bgr.copy()
    color = {
        "LOW": (0, 180, 0),
        "MEDIUM": (0, 180, 255),
        "HIGH": (0, 0, 255),
        "UNKNOWN": (180, 180, 180),
    }.get(risk.level, (180, 180, 180))

    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(output, contours, -1, color, 2)

    for key in ("com", "hip_center", "shoulder_center"):
        point = risk.metrics.get(key)
        if point:
            radius = 7 if key == "com" else 5
            cv2.circle(output, (int(point[0]), int(point[1])), radius, color, -1, cv2.LINE_AA)

    label = f"Risk: {risk.level}  Score: {risk.score}"
    cv2.rectangle(output, (12, 12), (380, 58), (0, 0, 0), -1)
    cv2.putText(output, label, (24, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    return output


def format_risk_summary(risk: RiskResult) -> str:
    metric_parts = []
    if "person_bed_overlap" in risk.metrics:
        metric_parts.append(f"overlap={risk.metrics['person_bed_overlap']}")
    if risk.metrics.get("torso_bed_angle_diff") is not None:
        metric_parts.append(f"torso-bed angle diff={risk.metrics['torso_bed_angle_diff']} deg")

    reasons = " | ".join(risk.reasons[:3]) if risk.reasons else "No specific reason."
    metrics = ", ".join(metric_parts)
    if metrics:
        return f"{risk.level} risk, score={risk.score}, {metrics}. {reasons}"
    return f"{risk.level} risk, score={risk.score}. {reasons}"


def _extract_landmarks(pose_results, width: int, height: int, min_visibility: float = 0.35) -> dict[int, tuple[int, int]]:
    if not pose_results:
        return {}

    raw_landmarks = None
    if hasattr(pose_results, "pose_landmarks") and pose_results.pose_landmarks:
        if hasattr(pose_results.pose_landmarks, "landmark"):
            raw_landmarks = pose_results.pose_landmarks.landmark
        else:
            raw_landmarks = pose_results.pose_landmarks[0]

    if raw_landmarks is None:
        return {}

    points = {}
    for idx, landmark in enumerate(raw_landmarks):
        visibility = getattr(landmark, "visibility", 1.0)
        presence = getattr(landmark, "presence", 1.0)
        if visibility < min_visibility or presence < min_visibility:
            continue

        x = int(np.clip(landmark.x * width, 0, width - 1))
        y = int(np.clip(landmark.y * height, 0, height - 1))
        points[idx] = (x, y)

    return points


def _bed_angle(mask: np.ndarray):
    binary = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    contour = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(contour)
    (_, _), (rw, rh), angle = rect
    if rw < rh:
        angle += 90.0
    return angle % 180.0


def _point_on_mask(mask: np.ndarray, point: tuple[int, int]) -> bool:
    x, y = int(point[0]), int(point[1])
    if y < 0 or y >= mask.shape[0] or x < 0 or x >= mask.shape[1]:
        return False
    return mask[y, x] > 0


def _count_limb_segments_outside_bed(
    mask: np.ndarray,
    landmarks: dict[int, tuple[int, int]],
    outside_ratio_threshold: float = 0.12,
) -> int:
    outside_count = 0
    for start_idx, end_idx in RISK_LIMB_CONNECTIONS:
        start = landmarks.get(start_idx)
        end = landmarks.get(end_idx)
        if start is None or end is None:
            continue

        sampled_points = _sample_line_points(start, end)
        if not sampled_points:
            continue

        outside_points = sum(not _point_on_mask(mask, point) for point in sampled_points)
        outside_ratio = outside_points / len(sampled_points)
        if outside_ratio >= outside_ratio_threshold:
            outside_count += 1

    return outside_count


def _sample_line_points(
    start: tuple[int, int],
    end: tuple[int, int],
    samples: int = 24,
) -> list[tuple[int, int]]:
    xs = np.linspace(start[0], end[0], samples)
    ys = np.linspace(start[1], end[1], samples)
    return [(int(round(x)), int(round(y))) for x, y in zip(xs, ys)]


def _midpoint(a: Optional[tuple[int, int]], b: Optional[tuple[int, int]]) -> Optional[tuple[int, int]]:
    if a is None and b is None:
        return None
    if a is None:
        return b
    if b is None:
        return a
    return ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)


def _estimate_com(landmarks: dict[int, tuple[int, int]]) -> Optional[tuple[int, int]]:
    shoulder_center = _midpoint(landmarks.get(LEFT_SHOULDER), landmarks.get(RIGHT_SHOULDER))
    hip_center = _midpoint(landmarks.get(LEFT_HIP), landmarks.get(RIGHT_HIP))
    if shoulder_center is None:
        return hip_center
    if hip_center is None:
        return shoulder_center

    return (
        int(shoulder_center[0] * 0.45 + hip_center[0] * 0.55),
        int(shoulder_center[1] * 0.45 + hip_center[1] * 0.55),
    )


def _distance_to_bed_edge(mask: np.ndarray, point: tuple[int, int]) -> Optional[float]:
    x, y = point
    if y < 0 or y >= mask.shape[0] or x < 0 or x >= mask.shape[1] or mask[y, x] == 0:
        return None

    binary = (mask > 0).astype(np.uint8)
    distance_map = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    return float(distance_map[y, x])


def _line_angle(start: tuple[int, int], end: tuple[int, int]) -> float:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    return np.degrees(np.arctan2(dy, dx)) % 180.0


def _angle_difference(a: float, b: float) -> float:
    diff = abs((a - b) % 180.0)
    return min(diff, 180.0 - diff)
