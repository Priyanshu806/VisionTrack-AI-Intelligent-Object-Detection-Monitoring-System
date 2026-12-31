"""File validation and safe filename utilities."""

import re
import uuid
from pathlib import Path
from typing import Set


class FileValidationError(ValueError):
    """Raised when an uploaded image or video fails validation rules."""


class FileValidator:
    """Validates uploaded file format, size, and generates safe storage names."""

    ALLOWED_IMAGE_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png"}
    ALLOWED_VIDEO_EXTENSIONS: Set[str] = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

    def __init__(self, max_image_mb: int = 10, max_video_mb: int = 100) -> None:
        self.max_image_bytes = max_image_mb * 1024 * 1024
        self.max_video_bytes = max_video_mb * 1024 * 1024

    def validate_image_path(self, file_path: str) -> Path:
        """Validate an image file on disk for existence, extension, and size."""
        path = Path(file_path)
        if not path.is_file():
            raise FileValidationError(f"Image file does not exist: {path.name}")
        self.validate_image_metadata(path.name, path.stat().st_size)
        return path

    def validate_video_path(self, file_path: str) -> Path:
        """Validate a video file on disk for existence, extension, and size."""
        path = Path(file_path)
        if not path.is_file():
            raise FileValidationError(f"Video file does not exist: {path.name}")
        self.validate_video_metadata(path.name, path.stat().st_size)
        return path

    def validate_image_metadata(self, filename: str, file_size_bytes: int) -> str:
        """Validate an image filename and byte size, returning normalized extension."""
        ext = Path(filename or "").suffix.lower()
        if ext not in self.ALLOWED_IMAGE_EXTENSIONS:
            allowed = ", ".join(sorted(self.ALLOWED_IMAGE_EXTENSIONS))
            raise FileValidationError(
                f"Unsupported image format '{ext or 'unknown'}'. Allowed: {allowed}"
            )
        if file_size_bytes <= 0:
            raise FileValidationError("Uploaded image file is empty.")
        if file_size_bytes > self.max_image_bytes:
            limit_mb = self.max_image_bytes // (1024 * 1024)
            raise FileValidationError(f"Image exceeds maximum size of {limit_mb} MB.")
        return ext

    def validate_video_metadata(self, filename: str, file_size_bytes: int) -> str:
        """Validate a video filename and byte size, returning normalized extension."""
        ext = Path(filename or "").suffix.lower()
        if ext not in self.ALLOWED_VIDEO_EXTENSIONS:
            allowed = ", ".join(sorted(self.ALLOWED_VIDEO_EXTENSIONS))
            raise FileValidationError(
                f"Unsupported video format '{ext or 'unknown'}'. Allowed: {allowed}"
            )
        if file_size_bytes <= 0:
            raise FileValidationError("Uploaded video file is empty.")
        if file_size_bytes > self.max_video_bytes:
            limit_mb = self.max_video_bytes // (1024 * 1024)
            raise FileValidationError(f"Video exceeds maximum size of {limit_mb} MB.")
        return ext

    @staticmethod
    def build_safe_filename(original_filename: str, prefix: str = "media") -> str:
        """Create a collision-free, path-traversal-safe filename."""
        raw_path = Path(original_filename or "file")
        ext = raw_path.suffix.lower()
        clean_stem = re.sub(r"[^a-zA-Z0-9_-]", "_", raw_path.stem)[:40].strip("_")
        if not clean_stem:
            clean_stem = prefix
        unique_id = uuid.uuid4().hex[:10]
        return f"{clean_stem}_{unique_id}{ext}"
