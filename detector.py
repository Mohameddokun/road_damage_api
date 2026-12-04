import math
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


class DamageTracker:
    """IoU + center-distance tracker with configurable min_hits for D40 potholes."""

    def __init__(
        self,
        iou_threshold: float = 0.15,
        max_lost: int = 5,
        default_min_hits: int = 1,
        pothole_min_hits: int = 2,
    ):
        self.iou_threshold = iou_threshold
        self.max_lost = max_lost
        self.default_min_hits = default_min_hits
        self.pothole_min_hits = pothole_min_hits

        self.next_id = 1
        self.tracks: dict[int, dict] = {}
        self.counted_ids: set[int] = set()
        self.unique_counts = {"D00": 0, "D10": 0, "D20": 0, "D40": 0}

    @staticmethod
    def _iou(box_a: tuple, box_b: tuple) -> float:
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        if inter <= 0:
            return 0.0
        area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
        area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
        denom = area_a + area_b - inter
        return inter / denom if denom > 0 else 0.0

    @staticmethod
    def _center_match_score(box_a: tuple, box_b: tuple) -> float:
        """Fallback for fast-moving potholes where consecutive boxes barely overlap."""
        cx1, cy1 = (box_a[0] + box_a[2]) / 2.0, (box_a[1] + box_a[3]) / 2.0
        cx2, cy2 = (box_b[0] + box_b[2]) / 2.0, (box_b[1] + box_b[3]) / 2.0
        dist = math.hypot(cx1 - cx2, cy1 - cy2)

        size_a = max(box_a[2] - box_a[0], box_a[3] - box_a[1], 1)
        size_b = max(box_b[2] - box_b[0], box_b[3] - box_b[1], 1)
        max_dist = 1.5 * ((size_a + size_b) / 2.0)

        if dist <= max_dist:
            return 0.01 + 0.14 * (1.0 - dist / max_dist)
        return 0.0

    def _required_hits(self, label: str) -> int:
        return self.pothole_min_hits if label == "D40" else self.default_min_hits

    def update(self, detections: list[dict]) -> list[dict]:
        candidates = []
        for tid, track in self.tracks.items():
            for d_idx, det in enumerate(detections):
                if track["label"] != det["label"]:
                    continue
                iou = self._iou(track["bbox"], det["bbox"])
                if iou >= self.iou_threshold:
                    score = 1.0 + iou
                else:
                    score = self._center_match_score(track["bbox"], det["bbox"])
                if score > 0:
                    candidates.append((score, tid, d_idx))

        candidates.sort(key=lambda x: x[0], reverse=True)
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        for _, tid, d_idx in candidates:
            if tid in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(d_idx)

            det = detections[d_idx]
            track = self.tracks[tid]
            track["bbox"] = det["bbox"]
            track["score"] = det["score"]
            track["hits"] += 1
            track["lost"] = 0

            if track["hits"] >= self._required_hits(track["label"]):
                track["confirmed"] = True
                if tid not in self.counted_ids:
                    self.counted_ids.add(tid)
                    if track["label"] in self.unique_counts:
                        self.unique_counts[track["label"]] += 1

        # Age out unmatched tracks
        for tid in list(self.tracks.keys()):
            if tid not in matched_tracks:
                self.tracks[tid]["lost"] += 1
                if self.tracks[tid]["lost"] > self.max_lost:
                    del self.tracks[tid]

        # Register new tracks for unmatched detections
        for d_idx, det in enumerate(detections):
            if d_idx in matched_dets:
                continue
            tid = self.next_id
            self.next_id += 1
            confirmed = 1 >= self._required_hits(det["label"])

            self.tracks[tid] = {
                "id": tid,
                "label": det["label"],
                "bbox": det["bbox"],
                "score": det["score"],
                "hits": 1,
                "lost": 0,
                "confirmed": confirmed,
            }
            if confirmed:
                self.counted_ids.add(tid)
                if det["label"] in self.unique_counts:
                    self.unique_counts[det["label"]] += 1

        return [
            t for t in self.tracks.values()
            if t["lost"] == 0 and t["confirmed"]
        ]


class RoadDamageDetector:
    def __init__(self, weights_path: str = "weights/best.pt", use_clahe: bool = True):
        self.model = YOLO(weights_path)
        self.use_clahe = use_clahe
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def create_tracker(self, pothole_min_hits: int = 2) -> DamageTracker:
        return DamageTracker(
            iou_threshold=0.15,
            max_lost=5,
            default_min_hits=1,
            pothole_min_hits=pothole_min_hits,
        )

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

    def predict_frame(
        self,
        frame: np.ndarray,
        conf: float = 0.33,
        use_clahe: bool | None = None,
        tracker: DamageTracker | None = None,
    ):
        conf = self._clamp_conf(conf)
        apply_clahe = self.use_clahe if use_clahe is None else use_clahe
        start = time.perf_counter()

        inp = self._preprocess(frame) if apply_clahe else frame
        results = self.model.predict(inp, imgsz=800, conf=conf, verbose=False)[0]

        raw_detections = []
        if results.boxes is not None:
            for box in results.boxes:
                cls_id = int(box.cls[0])
                raw_name = results.names.get(cls_id, str(cls_id))
                label = self._normalize_label(raw_name)
                score = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                raw_detections.append({
                    "id": None,
                    "label": label,
                    "bbox": (x1, y1, x2, y2),
                    "score": score,
                })

        # Single photos (tracker=None) draw every detection immediately;
        # Video/Live pass through DamageTracker (potholes require 2 frames).
        final_items = tracker.update(raw_detections) if tracker is not None else raw_detections

        counts = {"D00": 0, "D10": 0, "D20": 0, "D40": 0}
        annotated = frame.copy()

        for item in final_items:
            label = item["label"]
            score = item["score"]
            x1, y1, x2, y2 = item["bbox"]
            tid = item.get("id")

            if label in counts:
                counts[label] += 1

            color = CLASS_COLORS.get(label, (0, 255, 0))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            tag = f"{label} #{tid} {score:.2f}" if tid is not None else f"{label} {score:.2f}"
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

        tracker = self.create_tracker(pothole_min_hits=2)
        frames_processed = 0
        start_total = time.perf_counter()

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                annotated, _, _, _ = self.predict_frame(frame, conf=conf, tracker=tracker)
                writer.write(annotated)
                frames_processed += 1
        finally:
            cap.release()
            writer.release()

        total_elapsed = max(time.perf_counter() - start_total, 1e-6)
        avg_fps = round(frames_processed / total_elapsed, 2)
        unique_counts = dict(tracker.unique_counts)
        road_condition = self._assess_condition(unique_counts)

        return {
            "counts": unique_counts,
            "fps": avg_fps,
            "road_condition": road_condition,
            "frames_processed": frames_processed,
            "conf": conf,
        }
