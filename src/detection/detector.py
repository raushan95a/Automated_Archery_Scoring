"""
detector.py — YOLOv11 inference wrapper for bullet-hole detection.

Uses a -seg (segmentation) model by default so polygons are available for
the board calibrator's ellipse fit and tilt correction.

Classes (must match models/configs/bullet_scoring.yaml):
    0: bullet_hole
    1: target_board
    2: black_contour   (outer boundary of the printed black area;
                        used by board_calibrator as the PRIMARY calibration
                        source — its outer edge sits on ring-7 boundary at
                        ratio 0.35 of the full scoring radius.)
"""

from typing import List, Dict, Any, Optional, Tuple

import numpy as np
from ultralytics import YOLO


CLASS_BULLET_HOLE   = 0
CLASS_TARGET_BOARD  = 1
CLASS_BLACK_CONTOUR = 2


class BulletDetector:
    def __init__(self, weights: str = "models/weights/best.pt", conf: float = 0.4):
        self.model = YOLO(weights)
        self.conf = conf

    def detect(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Runs the model and returns boxes + per-class polygons (if model has a -seg head)
        + per-bullet-hole detector confidence.

        masks are only populated when the loaded weights are a -seg model;
        for a plain detection model, mask/polygon fields will be None and the
        calibrator falls back to bbox-only math.
        """
        results = self.model(image, conf=self.conf, verbose=False)[0]
        boxes = results.boxes
        masks = results.masks  # None if model has no segmentation head

        bullet_holes: List[Tuple[int, int]] = []
        bullet_hole_confidences: List[float] = []
        board: Optional[Tuple[float, float, float, float]] = None
        board_polygon: Optional[np.ndarray] = None
        board_confidence: Optional[float] = None
        black_contour: Optional[Tuple[float, float, float, float]] = None
        black_contour_polygon: Optional[np.ndarray] = None
        black_contour_confidence: Optional[float] = None

        for i, box in enumerate(boxes):
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            w, h = x2 - x1, y2 - y1

            polygon: Optional[np.ndarray] = None
            if masks is not None and i < len(masks.xy):
                polygon = masks.xy[i]  # Nx2 array of polygon (x, y) in pixel coords

            if cls == CLASS_BULLET_HOLE:
                bullet_holes.append((cx, cy))
                bullet_hole_confidences.append(conf)
            elif cls == CLASS_TARGET_BOARD and board is None:
                board = (cx, cy, w, h)
                board_polygon = polygon
                board_confidence = conf
            elif cls == CLASS_BLACK_CONTOUR and black_contour is None:
                black_contour = (cx, cy, w, h)
                black_contour_polygon = polygon
                black_contour_confidence = conf

        return {
            "bullet_holes": bullet_holes,
            "bullet_hole_confidences": bullet_hole_confidences,
            "board": board,
            "board_polygon": board_polygon,
            "board_confidence": board_confidence,
            "black_contour": black_contour,
            "black_contour_polygon": black_contour_polygon,
            "black_contour_confidence": black_contour_confidence,
            "raw_results": results,
        }

    def detect_with_scores(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Convenience wrapper: detection + calibration (with tilt correction) + scoring.

        Calibration priority: black_contour polygon > black_contour bbox >
        target_board polygon > target_board bbox (see board_calibrator.py).
        """
        from src.scoring.board_calibrator import calibrate
        from src.scoring.ring_scorer import score_bullets_from_detection, total_score

        out = self.detect(image)
        calib = calibrate(
            out["board"], out["black_contour"],
            board_polygon=out["board_polygon"],
            black_contour_polygon=out["black_contour_polygon"],
            image=image,
        )
        scored = score_bullets_from_detection(
            out["bullet_holes"], calib,
            confidences=out["bullet_hole_confidences"],
        )
        out["scored"] = scored
        out["total"] = total_score(scored)
        out["calibration"] = calib
        return out
