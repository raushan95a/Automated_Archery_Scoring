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
    draw_board,
    draw_hole,
    draw_calibration_debug,
    draw_total,
    save_annotated,
    _ring_color,
)


def test_ring_color():
    assert _ring_color(10) == _ring_color(9)
    assert _ring_color(0) == (140, 140, 140)
    assert _ring_color(9) != _ring_color(3)


def test_annotate_detection_returns_same_shape():
    img = np.full((480, 640, 3), 100, dtype=np.uint8)
    det = {
        "bullet_holes": [(320, 240), (340, 220)],
        "board": (320, 240, 400, 400),
    }
    scored = [
        {"id": 0, "bullet": (320, 240), "score": 9.2, "ring": 9, "confidence": 0.9},
        {"id": 1, "bullet": (340, 220), "score": 0.0, "ring": 0, "confidence": 0.8},
    ]
    out = annotate_detection(img, det, scored, total=9.2)
    assert out.shape == img.shape
    assert out.dtype == img.dtype
    assert out is not img


def test_annotate_detection_handles_no_scores():
    img = np.full((480, 640, 3), 100, dtype=np.uint8)
    det = {"bullet_holes": [(320, 240)], "board": None}
    out = annotate_detection(img, det, scored=None, total=0.0)
    assert out.shape == img.shape


def test_annotate_detection_handles_empty():
    img = np.full((480, 640, 3), 100, dtype=np.uint8)
    out = annotate_detection(img, {"bullet_holes": [], "board": None})
    assert out.shape == img.shape


def test_save_annotated_writes_file():
    img = np.full((480, 640, 3), 100, dtype=np.uint8)
    det = {"bullet_holes": [(320, 240)], "board": None}
    scored = [{"id": 0, "bullet": (320, 240), "score": 7.5, "ring": 7, "confidence": 0.85}]
    with tempfile.TemporaryDirectory() as tmp:
        out_path = os.path.join(tmp, "sub", "out.jpg")
        result = save_annotated(img, det, out_path, scored=scored, total=7.5)
        assert os.path.isfile(result)
        loaded = cv2.imread(result)
        assert loaded is not None
        assert loaded.shape == img.shape


def test_draw_board_and_hole_dont_crash():
    img = np.full((480, 640, 3), 100, dtype=np.uint8)
    draw_board(img, (320, 240, 300, 300))
    draw_hole(img, {"id": 0, "bullet": (320, 240), "score": 8.5, "ring": 8, "confidence": 0.9})


def test_draw_total_handles_long_breakdown():
    img = np.full((480, 640, 3), 100, dtype=np.uint8)
    scored = [{"id": i, "bullet": (200, 200), "score": 5.5, "ring": 5, "confidence": 0.9} for i in range(20)]
    draw_total(img, 110.0, scored)
