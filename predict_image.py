import argparse
from pathlib import Path

from config import INPUT_SIZE, MASK_THRESHOLD, MODEL_PATH, get_output_dir
from utils.io_utils import read_image_bgr
from utils.mediapipe_pose import PoseDetector
from utils.model_loader import load_unet_model
from utils.unet_inference import predict_bed_mask
from utils.visualization import overlay_mask, save_image_results


def parse_args():
    parser = argparse.ArgumentParser(description="單張圖片病床分割 + MediaPipe 人體姿態偵測")
    parser.add_argument("--image", required=True, type=Path, help="輸入圖片路徑")
    parser.add_argument("--model", default=MODEL_PATH, type=Path, help="U-Net .keras 模型路徑")
    return parser.parse_args()


def main():
    args = parse_args()

    try:
        image_bgr = read_image_bgr(args.image)
        model = load_unet_model(args.model)
        mask = predict_bed_mask(model, image_bgr, INPUT_SIZE, MASK_THRESHOLD)

        with PoseDetector(static_image_mode=True) as pose_detector:
            pose_results = pose_detector.process(image_bgr)
            overlay_bgr = overlay_mask(image_bgr, mask)
            overlay_pose_bgr = pose_detector.draw(overlay_bgr, pose_results)

        output_paths = save_image_results(
            get_output_dir(),
            args.image.stem,
            image_bgr,
            mask,
            overlay_pose_bgr,
        )

        print("完成，輸出檔案：")
        for label, path in output_paths.items():
            print(f"- {label}: {path}")
    except Exception as exc:
        print(f"錯誤：{exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
