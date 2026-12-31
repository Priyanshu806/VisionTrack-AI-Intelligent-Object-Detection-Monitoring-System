"""Phase 1 tests for VisionTrack AI file validation, annotation, and YOLO inference."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.detection import DetectedObject, MediaAnnotator, ObjectDetector
from app.utils import FileValidationError, FileValidator


def test_file_validator_accepts_valid_image_and_rejects_bad_ext():
    validator = FileValidator(max_image_mb=5, max_video_mb=50)
    assert validator.validate_image_metadata("street.jpg", 1024) == ".jpg"
    assert validator.validate_image_metadata("photo.JPEG", 2048) == ".jpeg"
    assert validator.validate_image_metadata("sample.png", 4096) == ".png"

    with pytest.raises(FileValidationError):
        validator.validate_image_metadata("script.exe", 1024)

    with pytest.raises(FileValidationError):
        validator.validate_image_metadata("empty.jpg", 0)

    with pytest.raises(FileValidationError):
        validator.validate_image_metadata("huge.png", 6 * 1024 * 1024)


def test_safe_filename_sanitizes_path_traversal():
    name = FileValidator.build_safe_filename("../../my weird file!.jpg", prefix="img")
    assert ".." not in name
    assert "/" not in name
    assert "\\" not in name
    assert name.endswith(".jpg")


def test_annotator_draws_boxes_without_mutating_input():
    frame = np.full((300, 400, 3), 240, dtype=np.uint8)
    original = frame.copy()
    detections = [
        DetectedObject(class_id=0, class_name="person", confidence=0.92, bbox=[40, 60, 180, 260]),
        DetectedObject(class_id=2, class_name="car", confidence=0.81, bbox=[210, 120, 370, 250]),
    ]

    annotator = MediaAnnotator()
    result = annotator.annotate(frame, detections, show_summary=True)

    assert result.shape == frame.shape
    assert np.array_equal(frame, original)
    assert not np.array_equal(result, frame)


@pytest.fixture(scope="module")
def detector():
    model_path = PROJECT_ROOT / "models" / "yolov8n.pt"
    return ObjectDetector(model_path=str(model_path), confidence_threshold=0.25)


def test_yolo_detector_loads_supported_classes(detector):
    classes = detector.get_supported_classes()
    assert len(classes) >= 80
    for expected in ("person", "car", "bicycle", "bus", "motorcycle"):
        assert expected in classes


def test_yolo_detector_real_image_inference(detector, tmp_path):
    """Verify real YOLO inference pipeline end-to-end on a valid image."""
    sample_image = tmp_path / "test_scene.jpg"
    canvas = np.full((480, 640, 3), 220, dtype=np.uint8)
    cv2.rectangle(canvas, (100, 180), (540, 400), (80, 120, 160), -1)
    cv2.imwrite(str(sample_image), canvas)

    out_image = tmp_path / "annotated_scene.jpg"
    result = detector.detect_image(str(sample_image), str(out_image))

    assert out_image.is_file()
    assert result.image_width == 640
    assert result.image_height == 480
    assert result.total_objects == len(result.detections)
    assert result.inference_time_ms > 0
    assert result.model_name == "yolov8n.pt"


def test_yolo_detector_real_video_inference(detector, tmp_path):
    """Verify real OpenCV + YOLO video processing pipeline end-to-end."""
    input_video = tmp_path / "sample.mp4"
    output_video = tmp_path / "annotated.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(input_video), fourcc, 10.0, (320, 240))
    for i in range(6):
        frame = np.full((240, 320, 3), 200, dtype=np.uint8)
        cv2.circle(frame, (50 + i * 35, 120), 25, (37, 99, 235), -1)
        writer.write(frame)
    writer.release()

    result = detector.detect_video(str(input_video), str(output_video), frame_stride=2)

    assert output_video.is_file()
    assert output_video.stat().st_size > 0
    assert result.total_frames == 6
    assert result.processed_frames == 3
    assert result.processing_time_sec > 0
