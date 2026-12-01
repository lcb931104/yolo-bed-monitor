from pathlib import Path

import cv2
import numpy as np


def ensure_file_exists(path: Path, label: str) -> Path:
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"{label} 不存在：{path}")
    if not path.is_file():
        raise FileNotFoundError(f"{label} 不是檔案：{path}")
    return path


def ensure_output_dir(path: Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_image_bgr(path: Path) -> np.ndarray:
    path = ensure_file_exists(path, "圖片檔案")
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV 無法讀取圖片，請確認格式是否正確：{path}")
    return image


def write_image(path: Path, image_bgr: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix or ".jpg"
    ok, buffer = cv2.imencode(suffix, image_bgr)
    if not ok:
        raise ValueError(f"OpenCV 無法編碼輸出圖片：{path}")
    buffer.tofile(str(path))


def make_output_path(output_dir: Path, input_path: Path, suffix: str, extension: str = ".jpg") -> Path:
    input_path = Path(input_path)
    extension = extension if extension.startswith(".") else f".{extension}"
    return Path(output_dir) / f"{input_path.stem}_{suffix}{extension}"
