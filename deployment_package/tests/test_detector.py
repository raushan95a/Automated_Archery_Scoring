"""
test_detector.py — Smoke tests for src/detection/detector.py.

Uses the real (untrained) YOLOv11s pretrained weights. We don't assert
on detection accuracy, just that the wrapper returns the expected
shape and that classes 0 (bullet_hole) and 1-2 (board/contour) are
routed correctly.
"""

import os
import pytest
import numpy as np

WEIGHTS = "models/weights/yolo11s.pt"
pytestmark = pytest.mark.skipif(
    not os.path.isfile(WEIGHTS),
    reason=f"pretrained weights not found at {WEIGHTS}",
)


@pytest.fixture(scope="module")
def detector():
    from src.detection.detector import BulletDetector
    return BulletDetector(weights=WEIGHTS, conf=0.01)


def test_detect_returns_expected_keys(detector):
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    out = detector.detect(img)
    assert "bullet_holes" in out
    assert "board" in out
    assert "black_contour" in out
    assert "raw_results" in out
    assert isinstance(out["bullet_holes"], list)


def test_detect_handles_blank_image(detector):
    out = detector.detect(np.zeros((640, 640, 3), dtype=np.uint8))
    # COCO pretrained model has no archery/bullet classes — blank image = 0 detections
    assert out["bullet_holes"] == []
    assert out["board"] is None
    assert out["black_contour"] is None


def test_detect_with_scores_returns_scored_and_total(detector):
    out = detector.detect_with_scores(np.zeros((640, 640, 3), dtype=np.uint8))
    assert "scored" in out
    assert "total" in out
    assert "calibration" in out
    assert out["total"] == 0.0
    assert out["scored"] == []
    # No board detected -> calibration should be None
    assert out["calibration"] is None


def test_class_constants():
    """Class id constants are exposed and stable."""
    from src.detection.detector import (
        CLASS_BULLET_HOLE,
        CLASS_TARGET_BOARD,
        CLASS_BLACK_CONTOUR,
    )
    assert CLASS_BULLET_HOLE == 0
    assert CLASS_TARGET_BOARD == 1
    assert CLASS_BLACK_CONTOUR == 2