"""
test_calibrator.py — Unit tests for src/scoring/board_calibrator.py.
"""

import numpy as np
import cv2
import pytest

from src.scoring.board_calibrator import (
    BLACK_CONTOUR_OUTER_RATIO,
    BOARD_TO_SCORING_RATIO,
    calibrate,
    correct_point,
    _fit_ellipse,
    _build_dewarp_homography,
)


# --- _fit_ellipse ---

def test_fit_ellipse_too_few_points_returns_none():
    assert _fit_ellipse(np.array([[0, 0], [1, 1], [2, 2]])) is None
    assert _fit_ellipse(None) is None
    assert _fit_ellipse(np.array([])) is None


def test_fit_ellipse_circle():
    """fitEllipse on a perfect circle returns (center, (d, d), 0)."""
    pts = [
        (320 + 100 * np.cos(t), 240 + 100 * np.sin(t))
        for t in np.linspace(0, 2 * np.pi, 50, endpoint=False)
    ]
    ellipse = _fit_ellipse(np.array(pts))
    assert ellipse is not None
    (cx, cy), (minor, major), angle = ellipse
    assert abs(cx - 320) < 2
    assert abs(cy - 240) < 2
    assert abs(minor - major) < 5  # minor == major for a circle
    assert major > 0


def test_fit_ellipse_squashed_oval():
    """A clearly squashed oval returns minor != major."""
    pts = [
        (320 + 200 * np.cos(t), 240 + 60 * np.sin(t))
        for t in np.linspace(0, 2 * np.pi, 50, endpoint=False)
    ]
    ellipse = _fit_ellipse(np.array(pts))
    assert ellipse is not None
    _, (minor, major), _ = ellipse
    assert major > minor + 30  # clearly squashed


# --- calibrate: bbox fallback path ---

def test_calibrate_bbox_fallback_no_polygons():
    """With only bbox tuples (no polygons), returns dict with homography=None."""
    out = calibrate(board=(500, 500, 800, 800))
    expected_radius = 400.0 * BOARD_TO_SCORING_RATIO
    assert out == {
        "cx": 500.0,
        "cy": 500.0,
        "radius": expected_radius,
        "homography": None,
        "source": "target_board_bbox",
    }


def test_calibrate_black_contour_preferred_over_board():
    out = calibrate(
        board=(500, 500, 800, 800),
        black_contour=(510, 490, 400, 400),
    )
    assert out["cx"] == 510.0
    assert out["cy"] == 490.0
    assert out["radius"] == pytest.approx(200.0 / BLACK_CONTOUR_OUTER_RATIO)
    assert out["homography"] is None


def test_calibrate_black_contour_bbox_uses_full_scoring_radius():
    """The black contour is ring-7's outside edge, not the whole target edge."""
    out = calibrate(black_contour=(320, 240, 200, 120))
    assert out["cx"] == 320.0
    assert out["cy"] == 240.0
    # Tilted bbox fallback uses the larger axis and expands from ring-7 radius
    # to the full scoring target radius.
    assert out["radius"] == pytest.approx(100.0 / BLACK_CONTOUR_OUTER_RATIO)


def test_calibrate_no_inputs_returns_none():
    assert calibrate() is None
    assert calibrate(board=None, black_contour=None) is None


# --- calibrate: polygon / homography path ---

def _circle_polygon(cx, cy, r, n=40):
    return np.array([
        (cx + r * np.cos(t), cy + r * np.sin(t))
        for t in np.linspace(0, 2 * np.pi, n, endpoint=False)
    ])


def test_calibrate_polygon_circle_has_identity_homography():
    """A perfect-circle polygon -> scale_y=1 -> homography is essentially identity."""
    poly = _circle_polygon(320, 240, 100)
    out = calibrate(black_contour_polygon=poly)
    assert out is not None
    assert out["cx"] == pytest.approx(320, abs=1)
    assert out["cy"] == pytest.approx(240, abs=1)
    assert out["radius"] == pytest.approx(100 / BLACK_CONTOUR_OUTER_RATIO, abs=1)
    assert out["homography"] is not None
    # Identity homography maps (320,240) -> (320,240) (within float precision)
    cx_corr, cy_corr = correct_point(320, 240, out["homography"])
    assert cx_corr == pytest.approx(320, abs=1)
    assert cy_corr == pytest.approx(240, abs=1)


def test_calibrate_polygon_squashed_oval_has_nonzero_homography():
    """A squashed ellipse -> homography is NOT identity (scale_y != 1)."""
    poly = np.array([
        (320 + 200 * np.cos(t), 240 + 60 * np.sin(t))
        for t in np.linspace(0, 2 * np.pi, 40, endpoint=False)
    ])
    out = calibrate(black_contour_polygon=poly)
    assert out is not None
    assert out["homography"] is not None
    # Mapping the center of the polygon should return the same center
    cx_corr, cy_corr = correct_point(320, 240, out["homography"])
    assert cx_corr == pytest.approx(320, abs=1)
    assert cy_corr == pytest.approx(240, abs=1)


def test_calibrate_black_contour_polygon_takes_priority_over_target_board_polygon():
    poly_b = _circle_polygon(100, 100, 50)
    poly_t = _circle_polygon(999, 999, 80)
    out = calibrate(
        board=(900, 900, 200, 200),
        board_polygon=poly_t,
        black_contour=(100, 100, 100, 100),
        black_contour_polygon=poly_b,
    )
    # Should use black_contour polygon (~100,100, reference r=50), expanded to
    # the full scoring radius.
    assert abs(out["cx"] - 100) < 2
    assert abs(out["cy"] - 100) < 2
    assert out["radius"] == pytest.approx(50 / BLACK_CONTOUR_OUTER_RATIO, abs=2)


# --- correct_point: pixel on a tilted board maps onto the un-tilted circle ---

def test_correct_point_pulls_squashed_axis_back_out():
    """A point at the squashed axis should be pulled outward (larger distance from center)."""
    poly = np.array([
        (320 + 200 * np.cos(t), 240 + 60 * np.sin(t))
        for t in np.linspace(0, 2 * np.pi, 40, endpoint=False)
    ])
    out = calibrate(black_contour_polygon=poly)
    H = out["homography"]

    # The ellipse fit reports (minor=120, major=400, angle=90deg) for this polygon:
    # the squashed axis is along y (height 120), the long axis is along x (width 400).
    # So a point that sits at the squashed (y) edge, (320, 240 +/- 60), should be
    # pulled outward to (320, 240 +/- 200) after dewarping.
    on_polygon_y = (320, 240 + 60)
    cx_c, cy_c = correct_point(*on_polygon_y, H)
    dist_after = ((cx_c - out["cx"]) ** 2 + (cy_c - out["cy"]) ** 2) ** 0.5
    assert dist_after > 150  # pulled outward; expect ~200


# --- 2-decimal scorer integration via calibration ---

def test_score_bullets_from_detection_uses_calibration_dict():
    """The new calibration dict format works with score_bullets_from_detection."""
    from src.scoring.ring_scorer import score_bullets_from_detection
    calib = {"cx": 500.0, "cy": 500.0, "radius": 250.0, "homography": None}
    scored = score_bullets_from_detection([(500, 500), (525, 500)], calib)
    assert scored[0]["score"] == 10.99
    assert 9.7 <= scored[1]["score"] <= 9.8


def test_score_bullets_from_detection_none_calibration_returns_zero():
    from src.scoring.ring_scorer import score_bullets_from_detection
    scored = score_bullets_from_detection([(100, 100), (200, 200)], None)
    assert all(r["score"] == 0.00 for r in scored)
