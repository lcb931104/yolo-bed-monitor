from pathlib import Path
import shutil
from types import SimpleNamespace
import tempfile

import cv2
import mediapipe as mp
import numpy as np

from config import POSE_MODEL_PATH


POSE_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
)


class PoseDetector:
    def __init__(
        self,
        static_image_mode: bool = False,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        pose_model_path: Path = POSE_MODEL_PATH,
    ):
        self.static_image_mode = static_image_mode
        self.min_visibility = min_detection_confidence
        self.frame_index = 0
        self.mode = None
        self.pose = None
        self.detector = None
        self.temp_pose_model_path = None

        if hasattr(mp, "solutions"):
            self._init_legacy_solutions(
                static_image_mode,
                model_complexity,
                min_detection_confidence,
                min_tracking_confidence,
            )
        else:
            self._init_tasks_api(
                pose_model_path,
                min_detection_confidence,
                min_tracking_confidence,
            )

    def _init_legacy_solutions(
        self,
        static_image_mode: bool,
        model_complexity: int,
        min_detection_confidence: float,
        min_tracking_confidence: float,
    ) -> None:
        self.mode = "solutions"
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_styles = mp.solutions.drawing_styles
        self.pose = self.mp_pose.Pose(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            enable_segmentation=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def _init_tasks_api(
        self,
        pose_model_path: Path,
        min_detection_confidence: float,
        min_tracking_confidence: float,
    ) -> None:
        pose_model_path = Path(pose_model_path)
        if not pose_model_path.exists():
            raise FileNotFoundError(
                "目前安裝的是新版 MediaPipe tasks-only 套件，需要 Pose Landmarker 模型檔。\n"
                f"請下載 pose_landmarker_lite.task 並放到：{pose_model_path}\n"
                "下載網址：https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
            )

        temp_model = tempfile.NamedTemporaryFile(delete=False, suffix=".task")
        self.temp_pose_model_path = Path(temp_model.name)
        temp_model.close()
        shutil.copyfile(pose_model_path, self.temp_pose_model_path)

        self.mode = "tasks"
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        running_mode = vision.RunningMode.IMAGE if self.static_image_mode else vision.RunningMode.VIDEO
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(self.temp_pose_model_path)),
            running_mode=running_mode,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.detector = vision.PoseLandmarker.create_from_options(options)

    def process(self, image_bgr: np.ndarray):
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        if self.mode == "solutions":
            image_rgb.flags.writeable = False
            return self.pose.process(image_rgb)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        if self.static_image_mode:
            return self.detector.detect(mp_image)

        timestamp_ms = int(self.frame_index * 1000 / 30)
        self.frame_index += 1
        return self.detector.detect_for_video(mp_image, timestamp_ms)

    def process_crop(self, crop_bgr: np.ndarray, crop_box: tuple[int, int, int, int], full_shape):
        crop_results = self.process(crop_bgr)
        return convert_crop_pose_to_full_image(crop_results, crop_box, full_shape, crop_bgr.shape)

    def draw(self, image_bgr: np.ndarray, pose_results) -> np.ndarray:
        output = image_bgr.copy()

        if _is_simple_landmark_result(pose_results):
            return _draw_simple_landmarks(output, pose_results.pose_landmarks[0], self.min_visibility)

        if self.mode == "solutions":
            if pose_results and pose_results.pose_landmarks:
                self.mp_drawing.draw_landmarks(
                    output,
                    pose_results.pose_landmarks,
                    self.mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=self.mp_styles.get_default_pose_landmarks_style(),
                )
            return output

        if not pose_results or not pose_results.pose_landmarks:
            return output

        height, width = output.shape[:2]
        landmarks = pose_results.pose_landmarks[0]
        points = []

        for landmark in landmarks:
            visibility = getattr(landmark, "visibility", 1.0)
            if visibility < self.min_visibility:
                points.append(None)
                continue
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            points.append((x, y))

        for start, end in POSE_CONNECTIONS:
            if start < len(points) and end < len(points) and points[start] and points[end]:
                cv2.line(output, points[start], points[end], (0, 255, 0), 2, cv2.LINE_AA)

        for point in points:
            if point:
                cv2.circle(output, point, 4, (0, 255, 255), -1, cv2.LINE_AA)

        return output

    def close(self) -> None:
        if self.pose is not None:
            self.pose.close()
        if self.detector is not None:
            self.detector.close()
        if self.temp_pose_model_path and self.temp_pose_model_path.exists():
            self.temp_pose_model_path.unlink(missing_ok=True)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def convert_crop_pose_to_full_image(pose_results, crop_box, full_shape, crop_shape):
    raw_landmarks = _get_raw_landmarks(pose_results)
    if not raw_landmarks:
        return SimpleNamespace(pose_landmarks=[])

    full_h, full_w = full_shape[:2]
    crop_h, crop_w = crop_shape[:2]
    x1, y1, x2, y2 = crop_box
    crop_w = max(1, crop_w)
    crop_h = max(1, crop_h)

    full_landmarks = []
    for landmark in raw_landmarks:
        full_x = (x1 + landmark.x * crop_w) / full_w
        full_y = (y1 + landmark.y * crop_h) / full_h
        full_landmarks.append(
            SimpleNamespace(
                x=float(full_x),
                y=float(full_y),
                z=float(getattr(landmark, "z", 0.0)),
                visibility=float(getattr(landmark, "visibility", 1.0)),
                presence=float(getattr(landmark, "presence", 1.0)),
            )
        )

    return SimpleNamespace(pose_landmarks=[full_landmarks])


def merge_pose_results(pose_results_list):
    merged_landmarks = []
    for pose_results in pose_results_list:
        raw_landmarks = _get_raw_landmarks(pose_results)
        if raw_landmarks:
            merged_landmarks.append(list(raw_landmarks))
    return SimpleNamespace(pose_landmarks=merged_landmarks)


def _get_raw_landmarks(pose_results):
    if not pose_results or not hasattr(pose_results, "pose_landmarks") or not pose_results.pose_landmarks:
        return None
    if hasattr(pose_results.pose_landmarks, "landmark"):
        return pose_results.pose_landmarks.landmark
    return pose_results.pose_landmarks[0]


def _is_simple_landmark_result(pose_results) -> bool:
    return (
        pose_results is not None
        and hasattr(pose_results, "pose_landmarks")
        and bool(pose_results.pose_landmarks)
        and isinstance(pose_results.pose_landmarks, list)
        and pose_results.pose_landmarks
        and isinstance(pose_results.pose_landmarks[0], list)
    )


def _draw_simple_landmarks(image_bgr: np.ndarray, landmarks, min_visibility: float) -> np.ndarray:
    output = image_bgr.copy()
    height, width = output.shape[:2]
    points = []

    for landmark in landmarks:
        visibility = getattr(landmark, "visibility", 1.0)
        if visibility < min_visibility:
            points.append(None)
            continue
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        points.append((x, y))

    for start, end in POSE_CONNECTIONS:
        if start < len(points) and end < len(points) and points[start] and points[end]:
            cv2.line(output, points[start], points[end], (0, 255, 0), 2, cv2.LINE_AA)

    for point in points:
        if point:
            cv2.circle(output, point, 4, (0, 255, 255), -1, cv2.LINE_AA)

    return output
