"""Core YOLO object detection engine for images and videos."""

import logging
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from .annotator import MediaAnnotator
from .models import DetectedObject, ImageDetectionResult, VideoDetectionResult

logger = logging.getLogger(__name__)


class ObjectDetector:
    """Encapsulates YOLO model loading, preprocessing, inference, and annotation."""

    def __init__(
        self,
        model_path: str = "models/yolov8n.pt",
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        image_size: int = 640,
        device: str = "auto",
        annotator: Optional[MediaAnnotator] = None,
    ) -> None:
        self.model_path = str(model_path)
        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.image_size = int(image_size)
        self.device = self._resolve_device(device)
        self.annotator = annotator or MediaAnnotator()

        self._validate_thresholds()
        self.model = self._load_model()
        self.class_names: Dict[int, str] = self.model.names
        self.model_name = Path(self.model_path).name

    def _validate_thresholds(self) -> None:
        """Ensure inference thresholds are within valid ranges."""
        if not 0.0 < self.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 (exclusive) and 1.")
        if not 0.0 < self.iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be between 0 (exclusive) and 1.")
        if self.image_size < 32:
            raise ValueError("image_size must be at least 32 pixels.")

    @staticmethod
    def _resolve_device(device: str) -> str:
        """Select CUDA GPU automatically when available, otherwise fall back to CPU."""
        requested = (device or "auto").strip().lower()
        if requested == "auto":
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        if requested.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA requested but unavailable; falling back to CPU.")
            return "cpu"
        return requested

    def _load_model(self) -> YOLO:
        """Load pretrained YOLO weights (auto-downloads to model_path if missing)."""
        target_path = Path(self.model_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Loading YOLO model '%s' on device '%s'", target_path, self.device)
        model = YOLO(str(target_path))
        return model

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """Ensure image is a valid 3-channel BGR NumPy array for OpenCV/YOLO."""
        if image is None or not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("Invalid or empty image array provided.")
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        return image

    def _extract_detections(self, result, width: int, height: int) -> List[DetectedObject]:
        """Parse Ultralytics YOLO result object into structured DetectedObject items."""
        detections: List[DetectedObject] = []
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy_list = boxes.xyxy.cpu().numpy()
        conf_list = boxes.conf.cpu().numpy()
        cls_list = boxes.cls.cpu().numpy().astype(int)

        for coords, conf, cls_id in zip(xyxy_list, conf_list, cls_list):
            x1 = max(0, min(width - 1, int(round(coords[0]))))
            y1 = max(0, min(height - 1, int(round(coords[1]))))
            x2 = max(0, min(width - 1, int(round(coords[2]))))
            y2 = max(0, min(height - 1, int(round(coords[3]))))
            class_name = str(self.class_names.get(int(cls_id), f"class_{cls_id}"))

            detections.append(
                DetectedObject(
                    class_id=int(cls_id),
                    class_name=class_name,
                    confidence=float(conf),
                    bbox=[x1, y1, x2, y2],
                )
            )

        # Sort highest confidence first for clean presentation
        detections.sort(key=lambda item: item.confidence, reverse=True)
        return detections

    def detect_frame(
        self,
        frame: np.ndarray,
        confidence_threshold: Optional[float] = None,
    ) -> Tuple[List[DetectedObject], float]:
        """Run YOLO inference on a single BGR image/frame array."""
        prepared = self.preprocess_image(frame)
        height, width = prepared.shape[:2]
        conf = (
            self.confidence_threshold
            if confidence_threshold is None
            else float(confidence_threshold)
        )

        start = time.perf_counter()
        results = self.model.predict(
            source=prepared,
            conf=conf,
            iou=self.iou_threshold,
            imgsz=self.image_size,
            device=self.device,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        detections = self._extract_detections(results[0], width, height)
        return detections, elapsed_ms

    def detect_image(
        self,
        input_path: str,
        output_path: str,
        confidence_threshold: Optional[float] = None,
    ) -> ImageDetectionResult:
        """Load an image from disk, detect objects, save annotated image, and return stats."""
        src = Path(input_path)
        if not src.is_file():
            raise FileNotFoundError(f"Input image not found: {src}")

        image = cv2.imread(str(src))
        if image is None:
            raise ValueError(f"Unable to decode image file: {src}")

        image = self.preprocess_image(image)
        height, width = image.shape[:2]

        detections, elapsed_ms = self.detect_frame(
            image, confidence_threshold=confidence_threshold
        )
        annotated = self.annotator.annotate(image, detections, show_summary=True)

        dst = Path(output_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        saved = cv2.imwrite(str(dst), annotated)
        if not saved:
            raise IOError(f"Failed to write annotated image to: {dst}")

        counts = dict(Counter(det.class_name for det in detections))

        return ImageDetectionResult(
            input_path=str(src),
            output_path=str(dst),
            image_width=width,
            image_height=height,
            total_objects=len(detections),
            object_counts=counts,
            detections=detections,
            inference_time_ms=elapsed_ms,
            model_name=self.model_name,
            device=self.device,
        )

    def detect_video(
        self,
        input_path: str,
        output_path: str,
        confidence_threshold: Optional[float] = None,
        frame_stride: int = 1,
    ) -> VideoDetectionResult:
        """Process a video frame-by-frame with OpenCV + YOLO and write annotated output."""
        src = Path(input_path)
        if not src.is_file():
            raise FileNotFoundError(f"Input video not found: {src}")
        if frame_stride < 1:
            raise ValueError("frame_stride must be >= 1.")

        capture = cv2.VideoCapture(str(src))
        if not capture.isOpened():
            raise ValueError(f"Unable to open video file: {src}")

        fps = float(capture.get(cv2.CAP_PROP_FPS) or 25.0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        dst = Path(output_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        # mp4v is widely available across Windows/Linux OpenCV builds
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(dst), fourcc, fps, (width, height))
        if not writer.isOpened():
            capture.release()
            raise IOError(f"Failed to initialize video writer for: {dst}")

        object_counts: Counter = Counter()
        confidence_sums: Dict[str, float] = defaultdict(float)
        confidence_counts: Dict[str, int] = defaultdict(int)
        last_detections: List[DetectedObject] = []
        max_objects_in_frame = 0
        processed_frames = 0
        frame_index = 0
        total_detections = 0

        start_time = time.perf_counter()
        try:
            while True:
                ret, frame = capture.read()
                if not ret:
                    break

                if frame_index % frame_stride == 0:
                    last_detections, _ = self.detect_frame(
                        frame, confidence_threshold=confidence_threshold
                    )
                    processed_frames += 1
                    total_detections += len(last_detections)
                    max_objects_in_frame = max(max_objects_in_frame, len(last_detections))

                    for det in last_detections:
                        object_counts[det.class_name] += 1
                        confidence_sums[det.class_name] += det.confidence
                        confidence_counts[det.class_name] += 1

                annotated = self.annotator.annotate(
                    frame, last_detections, show_summary=True
                )
                writer.write(annotated)
                frame_index += 1
        finally:
            capture.release()
            writer.release()

        elapsed_sec = time.perf_counter() - start_time
        avg_confidences = {
            cls_name: confidence_sums[cls_name] / confidence_counts[cls_name]
            for cls_name in confidence_counts
        }

        return VideoDetectionResult(
            input_path=str(src),
            output_path=str(dst),
            fps=fps,
            frame_width=width,
            frame_height=height,
            total_frames=max(total_frames, frame_index),
            processed_frames=processed_frames,
            total_detections=total_detections,
            max_objects_in_frame=max_objects_in_frame,
            object_counts=dict(object_counts),
            average_confidences=avg_confidences,
            processing_time_sec=elapsed_sec,
            model_name=self.model_name,
            device=self.device,
        )

    def get_supported_classes(self) -> List[str]:
        """Return all class names supported by the loaded YOLO model."""
        return [str(name) for _, name in sorted(self.class_names.items())]
