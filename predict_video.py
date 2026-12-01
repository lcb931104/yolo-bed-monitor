import argparse
import shutil
import tempfile
from pathlib import Path

import cv2

from config import (
    INPUT_SIZE,
    MASK_THRESHOLD,
    MODEL_PATH,
    FRAME_ANALYSIS_INTERVAL,
    YOLO_BED_CONFIDENCE,
    YOLO_BED_GATE_PADDING,
    YOLO_BED_MODEL,
    YOLO_CROP_PADDING,
    YOLO_PERSON_CONFIDENCE,
    YOLO_PERSON_MODEL,
    get_output_dir,
)
from utils.io_utils import ensure_file_exists
from utils.mediapipe_pose import PoseDetector, merge_pose_results
from utils.model_loader import load_unet_model
from utils.risk_assessment import assess_bed_exit_risk, draw_risk_overlay, has_valid_bed_mask
from utils.unet_inference import apply_bbox_gate_to_mask, predict_bed_mask
from utils.visualization import overlay_mask
from utils.yolo_bed import YoloBedDetector
from utils.yolo_person import YoloPersonDetector, crop_with_padding, draw_person_detection


RISK_COLORS = {
    "LOW": (0, 180, 0),
    "MEDIUM": (0, 180, 255),
    "HIGH": (0, 0, 255),
    "UNKNOWN": (180, 180, 180),
    "N/A": (180, 180, 180),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Video bed segmentation, YOLO-assisted pose, and bed-exit risk."
    )
    parser.add_argument("--video", required=True, type=Path, help="Input video path.")
    parser.add_argument("--model", default=MODEL_PATH, type=Path, help="U-Net .keras model path.")
    parser.add_argument("--show", action="store_true", help="Show preview while processing. Press q to stop.")
    parser.add_argument(
        "--yolo-interval",
        default=FRAME_ANALYSIS_INTERVAL,
        type=int,
        help="Run YOLO once every N frames and reuse the last person box between updates.",
    )
    parser.add_argument(
        "--show-yolo-box",
        action="store_true",
        help="Draw the selected YOLO person box and person mask.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    temp_input_path = None
    temp_output_path = None
    cap = None
    writer = None

    try:
        video_path = ensure_file_exists(args.video, "Video file")
        model = load_unet_model(args.model)
        yolo_person_detector = YoloPersonDetector(YOLO_PERSON_MODEL, YOLO_PERSON_CONFIDENCE)
        yolo_bed_detector = YoloBedDetector(YOLO_BED_MODEL, YOLO_BED_CONFIDENCE)

        temp_input = tempfile.NamedTemporaryFile(delete=False, suffix=video_path.suffix)
        temp_input_path = Path(temp_input.name)
        temp_input.close()
        shutil.copyfile(video_path, temp_input_path)

        cap = cv2.VideoCapture(str(temp_input_path))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV cannot open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if fps <= 1:
            fps = 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        output_path = get_output_dir() / f"{video_path.stem}_yolo_pose_risk.mp4"
        temp_output = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        temp_output_path = Path(temp_output.name)
        temp_output.close()

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(temp_output_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"OpenCV cannot create output video: {output_path}")

        yolo_interval = max(1, args.yolo_interval)
        frame_count = 0
        selected_person = None
        yolo_bed_box = None
        mask = None
        bed_detected = False

        print(f"Processing video: {video_path}")
        print(f"YOLO updates once every {yolo_interval} frame(s).")

        with PoseDetector(static_image_mode=False) as pose_detector:
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break

                if frame_bgr.shape[1] != width or frame_bgr.shape[0] != height:
                    frame_bgr = cv2.resize(frame_bgr, (width, height))

                if frame_count % yolo_interval == 0 or mask is None:
                    yolo_bed_box = yolo_bed_detector.detect_best_bed(frame_bgr)
                    if yolo_bed_box is not None:
                        raw_mask = predict_bed_mask(model, frame_bgr, INPUT_SIZE, MASK_THRESHOLD)
                        mask = apply_bbox_gate_to_mask(raw_mask, yolo_bed_box, YOLO_BED_GATE_PADDING)
                        bed_detected = has_valid_bed_mask(mask)
                    else:
                        mask = None
                        bed_detected = False

                if frame_count % yolo_interval == 0 or selected_person is None:
                    selected_person = yolo_person_detector.detect_person_nearest_bed(
                        frame_bgr,
                        mask if bed_detected else None,
                    )

                if bed_detected and selected_person is not None:
                    crop_bgr, crop_box = crop_with_padding(
                        frame_bgr,
                        selected_person.bbox,
                        YOLO_CROP_PADDING,
                    )
                    pose_results = pose_detector.process_crop(crop_bgr, crop_box, frame_bgr.shape)
                elif not bed_detected:
                    pose_results = _detect_all_people_poses(
                        pose_detector,
                        yolo_person_detector,
                        frame_bgr,
                    )
                else:
                    pose_results = pose_detector.process(frame_bgr)

                display_bgr = overlay_mask(frame_bgr, mask) if bed_detected else frame_bgr.copy()
                if args.show_yolo_box:
                    display_bgr = draw_person_detection(display_bgr, selected_person)

                overlay_pose_bgr = pose_detector.draw(display_bgr, pose_results)

                if bed_detected:
                    risk = assess_bed_exit_risk(mask, pose_results, frame_bgr.shape)
                    output_bgr = draw_risk_overlay(overlay_pose_bgr, mask, risk)
                    risk_level = risk.level
                else:
                    output_bgr = overlay_pose_bgr
                    risk_level = "N/A"
                    _draw_status_label(output_bgr, "No valid bed detected", RISK_COLORS["N/A"])

                _draw_video_info(output_bgr, frame_count, yolo_interval, risk_level)
                writer.write(output_bgr)
                frame_count += 1

                if args.show:
                    cv2.imshow("YOLO-assisted Video Bed Monitor", output_bgr)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

        shutil.copyfile(temp_output_path, output_path)
        print(f"Done. Processed {frame_count} frame(s).")
        print(f"Output video: {output_path}")
    except Exception as exc:
        print(f"Error: {exc}")
        raise SystemExit(1) from exc
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()
        for temp_path in (temp_input_path, temp_output_path):
            if temp_path and temp_path.exists():
                temp_path.unlink(missing_ok=True)


def _draw_status_label(image_bgr, text: str, color) -> None:
    cv2.rectangle(image_bgr, (12, 12), (430, 58), (0, 0, 0), -1)
    cv2.putText(image_bgr, text, (24, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)


def _draw_video_info(image_bgr, frame_index: int, yolo_interval: int, risk_level: str) -> None:
    info = f"Frame {frame_index} | YOLO every {yolo_interval} frames | Risk: {risk_level}"
    height = image_bgr.shape[0]
    cv2.rectangle(image_bgr, (12, height - 44), (670, height - 10), (0, 0, 0), -1)
    cv2.putText(
        image_bgr,
        info,
        (22, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def _detect_all_people_poses(pose_detector, yolo_person_detector, image_bgr):
    pose_results_list = []
    for person in yolo_person_detector.detect_people(image_bgr):
        crop_bgr, crop_box = crop_with_padding(image_bgr, person.bbox, YOLO_CROP_PADDING)
        pose_results_list.append(pose_detector.process_crop(crop_bgr, crop_box, image_bgr.shape))

    if pose_results_list:
        return merge_pose_results(pose_results_list)
    return pose_detector.process(image_bgr)


if __name__ == "__main__":
    main()
