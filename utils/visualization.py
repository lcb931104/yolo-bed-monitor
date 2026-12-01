from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from utils.io_utils import write_image


def overlay_mask(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    color_bgr=(0, 0, 255),
    alpha: float = 0.4,
) -> np.ndarray:
    overlay = image_bgr.copy()
    bed_area = mask > 0
    color_layer = np.zeros_like(image_bgr)
    color_layer[bed_area] = color_bgr
    overlay[bed_area] = cv2.addWeighted(image_bgr, 1.0 - alpha, color_layer, alpha, 0)[bed_area]
    return overlay


def mask_to_bgr(mask: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)


def save_three_panel(
    original_bgr: np.ndarray,
    mask: np.ndarray,
    overlay_pose_bgr: np.ndarray,
    output_path: Path,
    risk_text: str | None = None,
) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    original_rgb = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)
    overlay_rgb = cv2.cvtColor(overlay_pose_bgr, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(original_rgb)
    axes[0].set_title("Original")
    axes[1].imshow(mask, cmap="gray", vmin=0, vmax=255)
    axes[1].set_title("Bed Mask")
    axes[2].imshow(overlay_rgb)
    axes[2].set_title("Overlay + Pose")

    for axis in axes:
        axis.axis("off")

    if risk_text:
        fig.suptitle(risk_text, fontsize=12)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_image_results(
    output_dir: Path,
    stem: str,
    original_bgr: np.ndarray,
    mask: np.ndarray,
    overlay_pose_bgr: np.ndarray,
    risk_text: str | None = None,
) -> dict:
    output_dir = Path(output_dir)
    original_path = output_dir / f"{stem}_original.jpg"
    mask_path = output_dir / f"{stem}_mask.png"
    overlay_path = output_dir / f"{stem}_overlay_pose.jpg"
    panel_path = output_dir / f"{stem}_result_panel.jpg"

    write_image(original_path, original_bgr)
    write_image(mask_path, mask)
    write_image(overlay_path, overlay_pose_bgr)
    save_three_panel(original_bgr, mask, overlay_pose_bgr, panel_path, risk_text)

    return {
        "original": original_path,
        "mask": mask_path,
        "overlay_pose": overlay_path,
        "panel": panel_path,
    }
