"""Data models representing VisionTrack AI detection outputs."""

from dataclasses import asdict, dataclass, field
from typing import Dict, List


@dataclass
class DetectedObject:
    """Represents a single object detected by the YOLO model."""

    class_id: int
    class_name: str
    confidence: float
    bbox: List[int]  # [x1, y1, x2, y2] in pixel coordinates

    def to_dict(self) -> Dict:
        """Convert this detection to a JSON-serializable dictionary."""
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 4),
            "bbox": self.bbox,
        }


@dataclass
class ImageDetectionResult:
    """Represents the full result of running object detection on one image."""

    input_path: str
    output_path: str
    image_width: int
    image_height: int
    total_objects: int
    object_counts: Dict[str, int] = field(default_factory=dict)
    detections: List[DetectedObject] = field(default_factory=list)
    inference_time_ms: float = 0.0
    model_name: str = ""
    device: str = "cpu"

    def to_dict(self) -> Dict:
        """Convert this result to a JSON-serializable dictionary."""
        data = asdict(self)
        data["detections"] = [item.to_dict() for item in self.detections]
        data["inference_time_ms"] = round(float(self.inference_time_ms), 2)
        return data


@dataclass
class VideoDetectionResult:
    """Represents the full result of running object detection on one video."""

    input_path: str
    output_path: str
    fps: float
    frame_width: int
    frame_height: int
    total_frames: int
    processed_frames: int
    total_detections: int
    max_objects_in_frame: int
    object_counts: Dict[str, int] = field(default_factory=dict)
    average_confidences: Dict[str, float] = field(default_factory=dict)
    processing_time_sec: float = 0.0
    model_name: str = ""
    device: str = "cpu"

    def to_dict(self) -> Dict:
        """Convert this video detection summary to a JSON-serializable dictionary."""
        data = asdict(self)
        data["fps"] = round(float(self.fps), 2)
        data["processing_time_sec"] = round(float(self.processing_time_sec), 2)
        data["average_confidences"] = {
            name: round(float(score), 4)
            for name, score in self.average_confidences.items()
        }
        return data
