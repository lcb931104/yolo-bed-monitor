import threading
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox

import cv2
from PIL import Image, ImageTk

from config import (
    INPUT_SIZE,
    MASK_THRESHOLD,
    MODEL_PATH,
    YOLO_CROP_PADDING,
    YOLO_PERSON_CONFIDENCE,
    YOLO_PERSON_MODEL,
)
from utils.io_utils import read_image_bgr
from utils.mediapipe_pose import PoseDetector, merge_pose_results
from utils.model_loader import load_unet_model
from utils.risk_assessment import assess_bed_exit_risk, draw_risk_overlay, has_valid_bed_mask
from utils.unet_inference import predict_bed_mask
from utils.visualization import overlay_mask
from utils.yolo_person import YoloPersonDetector, crop_with_padding, draw_person_detection


RISK_COLORS = {
    "LOW": "#188038",
    "MEDIUM": "#f9ab00",
    "HIGH": "#d93025",
    "UNKNOWN": "#5f6368",
}


class ImagePredictApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Bed Monitor - Image Risk Assessment")
        self.root.geometry("900x760")
        self.root.minsize(760, 600)

        self.image_path = None
        self.model = None
        self.yolo_person_detector = None
        self.photo_refs = []
        self.show_yolo_box_var = tk.BooleanVar(value=False)

        self._build_ui()

    def _build_ui(self) -> None:
        top_frame = tk.Frame(self.root, padx=12, pady=10)
        top_frame.pack(fill=tk.X)

        self.path_var = tk.StringVar(value="No image selected")
        top_frame.columnconfigure(0, weight=1)
        self.path_entry = tk.Entry(top_frame, textvariable=self.path_var, state="readonly", width=1)
        self.path_entry.grid(row=0, column=0, sticky="ew")

        self.select_button = tk.Button(top_frame, text="Select Image", command=self.select_image)
        self.select_button.grid(row=0, column=1, padx=(8, 0))

        self.run_button = tk.Button(top_frame, text="Analyze", command=self.run_prediction)
        self.run_button.grid(row=0, column=2, padx=(8, 0))

        self.show_yolo_check = tk.Checkbutton(
            top_frame,
            text="Show YOLO person box",
            variable=self.show_yolo_box_var,
        )
        self.show_yolo_check.grid(row=0, column=3, padx=(12, 0))

        risk_frame = tk.Frame(self.root, padx=12, pady=8)
        risk_frame.pack(fill=tk.X)

        tk.Label(risk_frame, text="Risk Level:", font=("Microsoft JhengHei UI", 14, "bold")).pack(
            side=tk.LEFT
        )
        self.risk_var = tk.StringVar(value="N/A")
        self.risk_label = tk.Label(
            risk_frame,
            textvariable=self.risk_var,
            font=("Microsoft JhengHei UI", 22, "bold"),
            fg=RISK_COLORS["UNKNOWN"],
            padx=12,
        )
        self.risk_label.pack(side=tk.LEFT)

        self.status_var = tk.StringVar(value="Select an image, then click Analyze.")
        status_label = tk.Label(self.root, textvariable=self.status_var, anchor="w", padx=12)
        status_label.pack(fill=tk.X)

        self.result_frame = tk.Frame(self.root, padx=12, pady=12)
        self.result_frame.pack(fill=tk.BOTH, expand=True)

        self.image_title_var = tk.StringVar(value="Original")
        title_label = tk.Label(
            self.result_frame,
            textvariable=self.image_title_var,
            font=("Microsoft JhengHei UI", 12, "bold"),
        )
        title_label.pack(anchor="center", pady=(0, 8))

        self.image_label = tk.Label(self.result_frame, bg="#f2f2f2", relief=tk.SUNKEN)
        self.image_label.pack(fill=tk.BOTH, expand=True)

    def select_image(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        if not file_path:
            return

        self.image_path = Path(file_path)
        self.path_var.set(str(self.image_path))
        self.path_entry.xview_moveto(1.0)
        self.status_var.set("Image selected. Click Analyze.")
        self.risk_var.set("N/A")
        self.risk_label.config(fg=RISK_COLORS["UNKNOWN"])
        self.image_title_var.set("Original")

        try:
            image_bgr = read_image_bgr(self.image_path)
            self.photo_refs = [self._to_photo_image(image_bgr)]
            self.image_label.config(image=self.photo_refs[0])
        except Exception as exc:
            messagebox.showerror("Error", str(exc))

    def run_prediction(self) -> None:
        if self.image_path is None:
            messagebox.showwarning("No image selected", "Please select an image first.")
            return

        self.select_button.config(state=tk.DISABLED)
        self.run_button.config(state=tk.DISABLED)
        self.status_var.set("Analyzing. First model load may take a moment...")
        self.risk_var.set("RUNNING")
        self.risk_label.config(fg=RISK_COLORS["UNKNOWN"])
        self.image_title_var.set("Analyzing...")

        worker = threading.Thread(target=self._predict_worker, daemon=True)
        worker.start()

    def _predict_worker(self) -> None:
        try:
            image_bgr = read_image_bgr(self.image_path)

            if self.model is None:
                self.model = load_unet_model(MODEL_PATH)
            if self.yolo_person_detector is None:
                self.yolo_person_detector = YoloPersonDetector(
                    YOLO_PERSON_MODEL,
                    YOLO_PERSON_CONFIDENCE,
                )
            mask = predict_bed_mask(self.model, image_bgr, INPUT_SIZE, MASK_THRESHOLD)
            bed_detected = has_valid_bed_mask(mask)
            person_detection = self.yolo_person_detector.detect_person_nearest_bed(
                image_bgr,
                mask if bed_detected else None,
            )

            with PoseDetector(static_image_mode=True) as pose_detector:
                if bed_detected and person_detection is not None:
                    crop_bgr, crop_box = crop_with_padding(
                        image_bgr,
                        person_detection.bbox,
                        YOLO_CROP_PADDING,
                    )
                    pose_results = pose_detector.process_crop(crop_bgr, crop_box, image_bgr.shape)
                elif not bed_detected:
                    pose_results = _detect_all_people_poses(
                        pose_detector,
                        self.yolo_person_detector,
                        image_bgr,
                    )
                else:
                    pose_results = pose_detector.process(image_bgr)

                display_bgr = overlay_mask(image_bgr, mask) if bed_detected else image_bgr.copy()
                if self.show_yolo_box_var.get():
                    display_bgr = draw_person_detection(display_bgr, person_detection)
                overlay_pose_bgr = pose_detector.draw(display_bgr, pose_results)

            if bed_detected:
                risk = assess_bed_exit_risk(mask, pose_results, image_bgr.shape)
                result_bgr = draw_risk_overlay(overlay_pose_bgr, mask, risk)
                risk_level = risk.level
            else:
                result_bgr = overlay_pose_bgr
                risk_level = "N/A"

            self.root.after(
                0,
                lambda: self._show_results(result_bgr, risk_level),
            )
        except Exception as exc:
            traceback.print_exc()
            self.root.after(0, self._show_error, exc)

    def _show_results(self, risk_overlay_bgr, risk_level: str) -> None:
        self.photo_refs = [self._to_photo_image(risk_overlay_bgr)]
        self.image_label.config(image=self.photo_refs[0])
        self.image_title_var.set("Bed + Skeleton + Risk")
        self.risk_var.set(risk_level)
        self.risk_label.config(fg=RISK_COLORS.get(risk_level, RISK_COLORS["UNKNOWN"]))
        if risk_level == "N/A":
            self.status_var.set("Done. No valid bed detected. No file saved.")
        else:
            self.status_var.set("Done. No file saved.")
        self.select_button.config(state=tk.NORMAL)
        self.run_button.config(state=tk.NORMAL)

    def _show_error(self, exc: Exception) -> None:
        self.status_var.set("Analysis failed.")
        self.risk_var.set("ERROR")
        self.risk_label.config(fg=RISK_COLORS["HIGH"])
        self.image_title_var.set("Original")
        self.select_button.config(state=tk.NORMAL)
        self.run_button.config(state=tk.NORMAL)
        messagebox.showerror("Error", str(exc))

    def _to_photo_image(self, image_bgr, max_size=(820, 560)) -> ImageTk.PhotoImage:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image_rgb)
        image.thumbnail(max_size, Image.Resampling.LANCZOS)
        return ImageTk.PhotoImage(image)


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
    ImagePredictApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
