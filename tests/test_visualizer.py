"""
test_visualizer.py — Unit tests for src/utils/visualizer.py.
"""

import os
import tempfile
import cv2
import numpy as np
import pytest

from src.utils.visualizer import (
    annotate_detection,
    draw_rings,
    draw_arrow,
    draw_total,
    save_annotated,
    _score_band_to_color,
)


def test_score_band_to_color_boundaries():
    assert _score_band_to_color(10.0) == _score_band_to_color(9.5)  # both ring 10 (yellow)
    assert _score_band_to_color(0.0) == (160, 160, 160)            # miss = gray
    # Different ring -> different color
    assert _score_band_to_color(9.5) != _score_band_to_color(5.5)


def test_annotate_detection_returns_same_shape():
    img = np.full((480, 640, 3), 100, dtype=np.uint8)
    det = {
        "arrows": [(320, 240), (340, 220)],
        "rings": [{"cls": 5, "x1": 0, "y1": 0, "x2": 640, "y2": 480}],
    }
    scores = [
        {"arrow": (320, 240), "score": 9.0, "ring_cls": 5},
        {"arrow": (340, 220), "score": 0.0, "ring_cls": None},
    ]
    out = annotate_detection(img, det, scores, total=9.0)
    assert out.shape == img.shape
    assert out.dtype == img.dtype
    # Should not modify the input
    assert out is not img


def test_annotate_detection_handles_no_scores():
    img = np.full((480, 640, 3), 100, dtype=np.uint8)
    det = {"arrows": [(320, 240)], "rings": []}
    out = annotate_detection(img, det, scores=None, total=0.0)
    assert out.shape == img.shape


def test_annotate_detection_handles_empty():
    img = np.full((480, 640, 3), 100, dtype=np.uint8)
    out = annotate_detection(img, {"arrows": [], "rings": []})
    assert out.shape == img.shape


def test_save_annotated_writes_file():
    img = np.full((480, 640, 3), 100, dtype=np.uint8)
    det = {"arrows": [(320, 240)], "rings": []}
    scores = [{"arrow": (320, 240), "score": 7.5, "ring_cls": 3}]
    with tempfile.TemporaryDirectory() as tmp:
        out_path = os.path.join(tmp, "sub", "out.jpg")  # nested dir to test mkdir
        result = save_annotated(img, det, out_path, scores=scores, total=7.5)
        assert os.path.isfile(result)
        # Roundtrip read
        loaded = cv2.imread(result)
        assert loaded is not None
        assert loaded.shape == img.shape


def test_draw_rings_and_arrow_dont_crash():
    img = np.full((480, 640, 3), 100, dtype=np.uint8)
    draw_rings(img, [{"cls": 3, "x1": 100, "y1": 100, "x2": 300, "y2": 300}])
    draw_arrow(img, 200, 200, score=8.5, ring_cls=3)
    # If we got here, no crash


def test_draw_total_handles_long_breakdown():
    img = np.full((480, 640, 3), 100, dtype=np.uint8)
    arrows = [{"score": 5.5} for _ in range(20)]
    draw_total(img, 110.0, arrows)  # should truncate the breakdown
