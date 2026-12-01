import threading
import tkinter as tk
import traceback
from tkinter import messagebox

import cv2
from PIL import Image, ImageTk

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
)
from utils.mediapipe_pose import PoseDetector, merge_pose_results
from utils.model_loader import load_unet_model
from utils.risk_assessment import assess_bed_exit_risk, draw_risk_overlay, has_valid_bed_mask
from utils.unet_inference import apply_bbox_gate_to_mask, predict_bed_mask
from utils.visualization import overlay_mask
from utils.yolo_bed import YoloBedDetector
from utils.yolo_person import YoloPersonDetector, crop_with_padding, draw_person_detection


RISK_COLORS = {
    "LOW": "#188038",
    "MEDIUM": "#f9ab00",
    "HIGH": "#d93025",
    "UNKNOWN": "#5f6368",
    "N/A": "#5f6368",
    "READY": "#5f6368",
    "RUNNING": "#5f6368",
    "STOPPED": "#5f6368",
    "ERROR": "#d93025",
}


class WebcamPredictApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Bed Monitor - Webcam Risk Assessment")
        self.root.geometry("980x820")
        self.root.minsize(780, 660)

        self.model = None
        self.yolo_bed_detector = None
        self.yolo_person_detector = None
        self.photo_ref = None
        self.stop_event = threading.Event()
        self.worker = None

        self.camera_var = tk.IntVar(value=0)
        self.show_yolo_box_var = tk.BooleanVar(value=False)
        self.yolo_interval_var = tk.IntVar(value=FRAME_ANALYSIS_INTERVAL)
        self.risk_var = tk.StringVar(value="READY")
        self.status_var = tk.StringVar(value="Set camera index, then click Start.")

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        top_frame = tk.Frame(self.root, padx=12, pady=10)
        top_frame.pack(fill=tk.X)

        tk.Label(top_frame, text="Camera").pack(side=tk.LEFT)
        tk.Spinbox(top_frame, from_=0, to=10, width=5, textvariable=self.camera_var).pack(
            side=tk.LEFT,
            padx=(6, 14),
        )

        tk.Checkbutton(
            top_frame,
            text="Show YOLO person box",
            variable=self.show_yolo_box_var,
        ).pack(side=tk.LEFT)

        tk.Label(top_frame, text="YOLO interval").pack(side=tk.LEFT, padx=(16, 4))
        tk.Spinbox(top_frame, from_=1, to=60, width=5, textvariable=self.yolo_interval_var).pack(
            side=tk.LEFT
        )

        risk_frame = tk.Frame(self.root, padx=12, pady=8)
        risk_frame.pack(fill=tk.X)

        tk.Label(risk_frame, text="Risk Level:", font=("Microsoft JhengHei UI", 14, "bold")).pack(
            side=tk.LEFT
        )
        self.risk_label = tk.Label(
            risk_frame,
            textvariable=self.risk_var,
            font=("Microsoft JhengHei UI", 22, "bold"),
            fg=RISK_COLORS["READY"],
            padx=12,
        )
        self.risk_label.pack(side=tk.LEFT)

        tk.Label(self.root, textvariable=self.status_var, anchor="w", padx=12).pack(fill=tk.X)

        self.image_label = tk.Label(self.root, bg="#f2f2f2", relief=tk.SUNKEN)
        self.image_label.pack(fill=tk.BOTH, expand=True, padx=12, pady=(12, 6))

        controls_frame = tk.Frame(self.root, padx=12, pady=10)
        controls_frame.pack(fill=tk.X)

        inner = tk.Frame(controls_frame)
        inner.pack(anchor="center")

        self.start_button = tk.Button(inner, text="Start", width=12, command=self.start_webcam)
        self.start_button.pack(side=tk.LEFT, padx=6)

        self.stop_button = tk.Button(
            inner,
            text="Stop",
            width=12,
            command=self.stop_webcam,
            state=tk.DISABLED,
        )
        self.stop_button.pack(side=tk.LEFT, padx=6)

    def start_webcam(self) -> None:
        if self.worker and self.worker.is_alive():
            return

        self.stop_event.clear()
        self._set_controls_running(True)
        self._set_risk("RUNNING")
        self.status_var.set("Starting webcam. No file will be saved.")

        self.worker = threading.Thread(target=self._webcam_worker, daemon=True)
        self.worker.start()

    def stop_webcam(self) -> None:
        self.stop_event.set()
        self.status_var.set("Stopping...")

    def _webcam_worker(self) -> None:
        cap = None
        try:
            if self.model is None:
                self.root.after(0, lambda: self.status_var.set("Loading U-Net model..."))
                self.model = load_unet_model(MODEL_PATH)

            if self.yolo_person_detector is None:
                self.root.after(0, lambda: self.status_var.set("Loading YOLO model..."))
                self.yolo_person_detector = YoloPersonDetector(YOLO_PERSON_MODEL, YOLO_PERSON_CONFIDENCE)
            if self.yolo_bed_detector is None:
                self.root.after(0, lambda: self.status_var.set("Loading YOLO bed model..."))
                self.yolo_bed_detector = YoloBedDetector(YOLO_BED_MODEL, YOLO_BED_CONFIDENCE)

            camera_index = int(self.camera_var.get())
            cap = cv2.VideoCapture(camera_index)
            if not cap.isOpened():
                raise RuntimeError(f"Unable to open camera: {camera_index}")

            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            if fps <= 1:
                fps = 30.0
            delay_ms = max(1, int(1000 / fps))

            yolo_interval = max(1, int(self.yolo_interval_var.get()))
            frame_index = 0
            selected_person = None
            yolo_bed_box = None
            mask = None
            bed_detected = False

            with PoseDetector(static_image_mode=False) as pose_detector:
                while not self.stop_event.is_set():
                    ok, frame_bgr = cap.read()
                    if not ok:
                        raise RuntimeError("Unable to read frame from camera.")

                    if frame_index % yolo_interval == 0 or mask is None:
                        yolo_bed_box = self.yolo_bed_detector.detect_best_bed(frame_bgr)
                        if yolo_bed_box is not None:
                            raw_mask = predict_bed_mask(self.model, frame_bgr, INPUT_SIZE, MASK_THRESHOLD)
                            mask = apply_bbox_gate_to_mask(raw_mask, yolo_bed_box, YOLO_BED_GATE_PADDING)
                            bed_detected = has_valid_bed_mask(mask)
                        else:
                            mask = None
                            bed_detected = False

                    if frame_index % yolo_interval == 0 or selected_person is None:
                        selected_person = self.yolo_person_detector.detect_person_nearest_bed(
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
                            self.yolo_person_detector,
                            frame_bgr,
                        )
                    else:
                        pose_results = pose_detector.process(frame_bgr)

                    display_bgr = overlay_mask(frame_bgr, mask) if bed_detected else frame_bgr.copy()
                    if self.show_yolo_box_var.get():
                        display_bgr = draw_person_detection(display_bgr, selected_person)

                    overlay_pose_bgr = pose_detector.draw(display_bgr, pose_results)

                    if bed_detected:
                        risk = assess_bed_exit_risk(mask, pose_results, frame_bgr.shape)
                        output_bgr = draw_risk_overlay(overlay_pose_bgr, mask, risk)
                        risk_level = risk.level
                    else:
                        output_bgr = overlay_pose_bgr
                        risk_level = "N/A"
                        _draw_status_label(output_bgr, "No valid bed detected", (180, 180, 180))

                    self.root.after(
                        0,
                        lambda image=output_bgr.copy(), level=risk_level, frame=frame_index: self._show_frame(
                            image,
                            level,
                            frame,
                        ),
                    )

                    frame_index += 1
                    if self.stop_event.wait(delay_ms / 1000):
                        break

            self.root.after(0, lambda: self._finish("Stopped. No file saved.", "STOPPED"))
        except Exception as exc:
            traceback.print_exc()
            self.root.after(0, self._show_error, exc)
        finally:
            if cap is not None:
                cap.release()

    def _show_frame(self, image_bgr, risk_level: str, frame_index: int) -> None:
        self.photo_ref = self._to_photo_image(image_bgr)
        self.image_label.config(image=self.photo_ref)
        self._set_risk(risk_level)
        self.status_var.set(f"Camera frame {frame_index}. No file saved.")

    def _finish(self, status: str, risk_level: str) -> None:
        self.status_var.set(status)
        self._set_risk(risk_level)
        self._set_controls_running(False)

    def _show_error(self, exc: Exception) -> None:
        self.status_var.set("Webcam analysis failed.")
        self._set_risk("ERROR")
        self._set_controls_running(False)
        messagebox.showerror("Error", str(exc))

    def _set_risk(self, level: str) -> None:
        self.risk_var.set(level)
        self.risk_label.config(fg=RISK_COLORS.get(level, RISK_COLORS["UNKNOWN"]))

    def _set_controls_running(self, running: bool) -> None:
        self.start_button.config(state=tk.DISABLED if running else tk.NORMAL)
        self.stop_button.config(state=tk.NORMAL if running else tk.DISABLED)

    def _to_photo_image(self, image_bgr, max_size=(920, 600)) -> ImageTk.PhotoImage:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image_rgb)
        image.thumbnail(max_size, Image.Resampling.LANCZOS)
        return ImageTk.PhotoImage(image)

    def _on_close(self) -> None:
        self.stop_event.set()
        self.root.destroy()


def _draw_status_label(image_bgr, text: str, color) -> None:
    cv2.rectangle(image_bgr, (12, 12), (430, 58), (0, 0, 0), -1)
    cv2.putText(image_bgr, text, (24, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)


def _detect_all_people_poses(pose_detector, yolo_person_detector, image_bgr):
    pose_results_list = []
    for person in yolo_person_detector.detect_people(image_bgr):
        crop_bgr, crop_box = crop_with_padding(image_bgr, person.bbox, YOLO_CROP_PADDING)
        pose_results_list.append(pose_detector.process_crop(crop_bgr, crop_box, image_bgr.shape))

    if pose_results_list:
        return merge_pose_results(pose_results_list)
    return pose_detector.process(image_bgr)


def main():
    root = tk.Tk()
    WebcamPredictApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
