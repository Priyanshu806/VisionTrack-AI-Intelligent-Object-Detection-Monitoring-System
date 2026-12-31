"""Simple command-line runner to test the VisionTrack AI YOLO detection engine."""

import argparse
import json
import sys
from pathlib import Path

# Allow running directly as: python backend/detect_cli.py ...
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.detection import ObjectDetector
from app.utils import FileValidator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="VisionTrack AI - Phase 1 YOLO Object Detection CLI"
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Path to an input image (.jpg/.jpeg/.png) or video (.mp4/.avi/.mov/.mkv/.webm)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output path for the annotated image or video.",
    )
    parser.add_argument(
        "--model",
        default=str(PROJECT_ROOT / "models" / "yolov8n.pt"),
        help="Path to YOLO model weights (auto-downloads if missing).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold between 0 and 1 (default: 0.25).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Video frame stride (1 = run YOLO on every frame).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_path = Path(args.source).resolve()
    validator = FileValidator()
    ext = source_path.suffix.lower()

    detector = ObjectDetector(
        model_path=args.model,
        confidence_threshold=args.conf,
    )

    if ext in validator.ALLOWED_IMAGE_EXTENSIONS:
        validator.validate_image_path(str(source_path))
        output_path = (
            Path(args.output)
            if args.output
            else PROJECT_ROOT / "storage" / "results" / "images" / f"detected_{source_path.name}"
        )
        result = detector.detect_image(str(source_path), str(output_path))
    elif ext in validator.ALLOWED_VIDEO_EXTENSIONS:
        validator.validate_video_path(str(source_path))
        output_path = (
            Path(args.output)
            if args.output
            else PROJECT_ROOT / "storage" / "results" / "videos" / f"detected_{source_path.stem}.mp4"
        )
        result = detector.detect_video(
            str(source_path), str(output_path), frame_stride=args.stride
        )
    else:
        raise SystemExit(
            f"Unsupported file type '{ext}'. Provide a supported image or video."
        )

    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
