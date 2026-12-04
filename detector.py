import time
import cv2
import numpy as np
from ultralytics import YOLO

CLASS_COLORS = {
    "D00": (255, 191, 0),   # Cyan-Blue (BGR)
    "D10": (0, 215, 255),   # Gold
    "D20": (0, 140, 255),   # Orange
    "D40": (68, 68, 239),   # Red
}

LABEL_ALIASES = {
    "d00": "D00",
    "longitudinal": "D00",
    "longitudinal crack": "D00",
    "d10": "D10",
    "transverse": "D10",
    "transverse crack": "D10",
    "d20": "D20",
    "alligator": "D20",
    "alligator crack": "D20",
    "d40": "D40",
    "pothole": "D40",
    "potholes": "D40",
}


class RoadDamageDetector:
    def __init__(self, weights_path: str = "weights/best.pt", use_clahe: bool = True):
        self.model = YOLO(weights_path)
        self.use_clahe = use_clahe
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        l_enhanced = self.clahe.apply(l_channel)
        merged = cv2.merge((l_enhanced, a_channel, b_channel))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    @staticmethod
    def _clamp_conf(conf: float) -> float:
        return max(0.05, min(0.95, float(conf)))

    @staticmethod
    def _normalize_label(raw_name: str) -> str:
        key = str(raw_name).strip().lower()
        for prefix in ("d00", "d10", "d20", "d40"):
            if key.startswith(prefix):
                return prefix.upper()
        return LABEL_ALIASES.get(key, str(raw_name))

    @staticmethod
    def _assess_condition(counts: dict) -> str:
        total = sum(counts.values())
        if total == 0:
            return "Good"
        if counts.get("D40", 0) >= 1 or counts.get("D20", 0) >= 2 or total >= 5:
            return "Dangerous"
        return "Fair"

    def predict_frame(self, frame: np.ndarray, conf: float = 0.33, use_clahe: bool | None = None):
        conf = self._clamp_conf(conf)
        apply_clahe = self.use_clahe if use_clahe is None else use_clahe
        start = time.perf_counter()

        inp = self._preprocess(frame) if apply_clahe else frame
        results = self.model.predict(inp, imgsz=800, conf=conf, verbose=False)[0]

        counts = {"D00": 0, "D10": 0, "D20": 0, "D40": 0}
        annotated = frame.copy()

        if results.boxes is not None:
            for box in results.boxes:
                cls_id = int(box.cls[0])
                raw_name = results.names.get(cls_id, str(cls_id))
                label = self._normalize_label(raw_name)
                score = float(box.conf[0])

                if label in counts:
                    counts[label] += 1

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                color = CLASS_COLORS.get(label, (0, 255, 0))
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

                tag = f"{label} {score:.2f}"
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                cv2.rectangle(annotated, (x1, max(0, y1 - th - 8)), (x1 + tw + 6, y1), color, -1)
                cv2.putText(
                    annotated,
                    tag,
                    (x1 + 3, max(th + 2, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (15, 15, 15),
                    2,
                )

        elapsed = max(time.perf_counter() - start, 1e-6)
        fps = round(1.0 / elapsed, 2)
        road_condition = self._assess_condition(counts)

        return annotated, counts, fps, road_condition

    def process_video(self, input_path: str, output_path: str, conf: float = 0.33):
        conf = self._clamp_conf(conf)
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError("Could not open uploaded video file.")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, src_fps, (width, height))

        total_counts = {"D00": 0, "D10": 0, "D20": 0, "D40": 0}
        frames_processed = 0
        start_total = time.perf_counter()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                annotated, frame_counts, _, _ = self.predict_frame(frame, conf=conf)
                writer.write(annotated)

                for k in total_counts:
                    total_counts[k] += frame_counts[k]
                frames_processed += 1
        finally:
            cap.release()
            writer.release()

        total_elapsed = max(time.perf_counter() - start_total, 1e-6)
        avg_fps = round(frames_processed / total_elapsed, 2)
        road_condition = self._assess_condition(total_counts)

        return {
            "counts": total_counts,
            "fps": avg_fps,
            "road_condition": road_condition,
            "frames_processed": frames_processed,
            "conf": conf,
        }
