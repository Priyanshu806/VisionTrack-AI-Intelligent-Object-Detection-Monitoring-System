"""Object detection engine package for VisionTrack AI."""

from .annotator import MediaAnnotator
from .detector import ObjectDetector
from .models import DetectedObject, ImageDetectionResult, VideoDetectionResult

__all__ = [
    "DetectedObject",
    "ImageDetectionResult",
    "MediaAnnotator",
    "ObjectDetector",
    "VideoDetectionResult",
]
