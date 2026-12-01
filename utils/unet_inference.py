from typing import Tuple

import cv2
import numpy as np


def predict_bed_mask(
    model,
    image_bgr: np.ndarray,
    input_size: Tuple[int, int] = (128, 128),
    threshold: float = 0.5,
) -> np.ndarray:
    original_h, original_w = image_bgr.shape[:2]
    model_input_shape = getattr(model, "input_shape", None)

    if isinstance(model_input_shape, list):
        model_input_shape = model_input_shape[0]

    if model_input_shape and len(model_input_shape) == 4:
        _, model_h, model_w, model_c = model_input_shape
        if model_h and model_w:
            input_size = (int(model_w), int(model_h))
        else:
            model_c = image_bgr.shape[-1]
    else:
        model_c = image_bgr.shape[-1]

    resized = cv2.resize(image_bgr, input_size, interpolation=cv2.INTER_AREA)

    if model_c == 1:
        model_input = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        model_input = np.expand_dims(model_input, axis=-1)
    else:
        model_input = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    model_input = model_input.astype(np.float32) / 255.0
    model_input = np.expand_dims(model_input, axis=0)

    prediction = model.predict(model_input, verbose=0)
    mask = np.asarray(prediction)[0]

    if mask.ndim == 3:
        if mask.shape[-1] == 1:
            mask = mask[:, :, 0]
        else:
            mask = np.argmax(mask, axis=-1)

    binary_mask = (mask >= threshold).astype(np.uint8) * 255
    binary_mask = cv2.resize(binary_mask, (original_w, original_h), interpolation=cv2.INTER_NEAREST)
    return binary_mask


def predict_bed_mask_in_roi(
    model,
    image_bgr: np.ndarray,
    roi_box: tuple[int, int, int, int] | None,
    input_size: Tuple[int, int] = (128, 128),
    threshold: float = 0.5,
) -> np.ndarray:
    if roi_box is None:
        return predict_bed_mask(model, image_bgr, input_size, threshold)

    height, width = image_bgr.shape[:2]
    x1, y1, x2, y2 = roi_box
    x1 = int(np.clip(x1, 0, width - 1))
    y1 = int(np.clip(y1, 0, height - 1))
    x2 = int(np.clip(x2, x1 + 1, width))
    y2 = int(np.clip(y2, y1 + 1, height))

    crop_bgr = image_bgr[y1:y2, x1:x2]
    crop_mask = predict_bed_mask(model, crop_bgr, input_size, threshold)

    full_mask = np.zeros((height, width), dtype=np.uint8)
    full_mask[y1:y2, x1:x2] = crop_mask
    return full_mask


def apply_bbox_gate_to_mask(
    mask: np.ndarray,
    bbox: tuple[int, int, int, int] | None,
    padding_ratio: float = 0.18,
) -> np.ndarray:
    if bbox is None:
        return np.zeros_like(mask)

    height, width = mask.shape[:2]
    x1, y1, x2, y2 = bbox
    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)
    pad_x = int(box_w * padding_ratio)
    pad_y = int(box_h * padding_ratio)

    x1 = int(np.clip(x1 - pad_x, 0, width - 1))
    y1 = int(np.clip(y1 - pad_y, 0, height - 1))
    x2 = int(np.clip(x2 + pad_x, x1 + 1, width))
    y2 = int(np.clip(y2 + pad_y, y1 + 1, height))

    gated_mask = np.zeros_like(mask)
    gated_mask[y1:y2, x1:x2] = mask[y1:y2, x1:x2]
    return gated_mask
