from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "病床分割模型.keras 的副本"

INPUT_SIZE = (128, 128)
MASK_THRESHOLD = 0.5
OUTPUT_DIR = "outputs"
POSE_MODEL_PATH = BASE_DIR / "pose_landmarker_lite.task"

YOLO_PERSON_MODEL = "yolo26n-seg.pt"
YOLO_PERSON_CONFIDENCE = 0.25
YOLO_CROP_PADDING = 0.18

YOLO_BED_MODEL = "yolo26n-seg.pt"
YOLO_BED_CONFIDENCE = 0.20
YOLO_BED_GATE_PADDING = 0.18

FRAME_ANALYSIS_INTERVAL = 10


def get_output_dir() -> Path:
    output_dir = BASE_DIR / OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir
