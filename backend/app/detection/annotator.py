"""OpenCV annotation utilities for drawing bounding boxes and labels."""

from typing import Dict, List, Tuple

import cv2
import numpy as np

from .models import DetectedObject


class MediaAnnotator:
    """Draws bounding boxes, labels, and summary overlays on images/frames."""

    # Curated BGR palette with crisp contrast (professional blue-first theme)
    CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
        "person": (235, 99, 37),       # Royal Blue
        "car": (129, 185, 16),         # Emerald
        "bicycle": (11, 158, 245),     # Amber
        "bus": (68, 68, 239),          # Red-Coral
        "motorcycle": (212, 182, 6),   # Cyan
        "truck": (246, 92, 139),       # Violet
    }

    FALLBACK_PALETTE_BGR: List[Tuple[int, int, int]] = [
        (235, 99, 37),   # Blue
        (129, 185, 16),  # Green
        (11, 158, 245),  # Amber
        (212, 182, 6),   # Cyan
        (68, 68, 239),   # Red
        (153, 72, 236),  # Pink
        (246, 92, 139),  # Purple
        (184, 163, 148), # Slate
    ]

    def __init__(self, font_scale: float = 0.55, line_thickness: int = 2) -> None:
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = font_scale
        self.line_thickness = line_thickness

    def get_color(self, class_id: int, class_name: str) -> Tuple[int, int, int]:
        """Return a consistent BGR color for a given object class."""
        key = class_name.lower()
        if key in self.CLASS_COLORS_BGR:
            return self.CLASS_COLORS_BGR[key]
        return self.FALLBACK_PALETTE_BGR[class_id % len(self.FALLBACK_PALETTE_BGR)]

    def annotate(
        self,
        frame: np.ndarray,
        detections: List[DetectedObject],
        show_summary: bool = True,
    ) -> np.ndarray:
        """Return a copy of the image/frame annotated with bounding boxes and labels."""
        annotated = frame.copy()
        height, width = annotated.shape[:2]

        # Scale box thickness gently for high-resolution images
        scale_factor = max(0.8, min(2.2, max(width, height) / 960.0))
        thickness = max(2, int(round(self.line_thickness * scale_factor)))
        font_scale = max(0.45, self.font_scale * scale_factor)

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = self.get_color(det.class_id, det.class_name)

            # Draw main bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            # Format label text: e.g. "person 94%"
            label = f"{det.class_name} {det.confidence * 100:.0f}%"
            (text_w, text_h), baseline = cv2.getTextSize(
                label, self.font, font_scale, max(1, thickness - 1)
            )

            pad_x, pad_y = 6, 4
            label_y1 = max(0, y1 - text_h - baseline - pad_y * 2)
            label_y2 = label_y1 + text_h + baseline + pad_y * 2
            label_x2 = min(width, x1 + text_w + pad_x * 2)

            # Filled label badge
            cv2.rectangle(annotated, (x1, label_y1), (label_x2, label_y2), color, -1)
            cv2.putText(
                annotated,
                label,
                (x1 + pad_x, label_y2 - baseline - pad_y),
                self.font,
                font_scale,
                (255, 255, 255),
                max(1, thickness - 1),
                cv2.LINE_AA,
            )

        if show_summary:
            summary_text = f"Objects Detected: {len(detections)}"
            self._draw_summary_badge(annotated, summary_text)

        return annotated

    def _draw_summary_badge(self, frame: np.ndarray, text: str) -> None:
        """Draw a translucent top-left badge showing total detected objects."""
        font_scale = 0.6
        thickness = 2
        (text_w, text_h), baseline = cv2.getTextSize(
            text, self.font, font_scale, thickness
        )
        pad_x, pad_y = 12, 8
        box_x1, box_y1 = 12, 12
        box_x2 = box_x1 + text_w + pad_x * 2
        box_y2 = box_y1 + text_h + baseline + pad_y * 2

        overlay = frame.copy()
        # Deep slate-blue badge background (BGR)
        cv2.rectangle(overlay, (box_x1, box_y1), (box_x2, box_y2), (82, 42, 15), -1)
        cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)

        cv2.putText(
            frame,
            text,
            (box_x1 + pad_x, box_y2 - baseline - pad_y),
            self.font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
