"""
test_scorer.py — Unit tests for src/scoring/ring_scorer.py
"""

import math
import pytest

from src.scoring.ring_scorer import (
    DECIMAL_PRECISION,
    RINGS,
    compute_score,
    score_all_bullets,
    score_bullets_from_detection,
    total_score,
)


# --- compute_score (geometry) ---

def test_bullseye_scores_10():
    """Dead center should score exactly 10.00."""
    assert compute_score(500, 500, 500, 500, 250) == 10.00


def test_within_ring_10_band_scores_10():
    """Anywhere inside the inner 5% radius is still bullseye (10.00)."""
    assert compute_score(512, 500, 500, 500, 250) == 10.00


def test_complete_miss_scores_0():
    """Outside the board -> 0.00."""
    assert compute_score(800, 500, 500, 500, 250) == 0.00


def test_decimal_precision_constant_is_2():
    assert DECIMAL_PRECISION == 2


def test_decimal_interpolation_ring_9_mid():
    """ratio = 0.10 sits in the middle of ring 9 (0.05-0.15) -> ~9.50."""
    # distance 25, radius 250 -> ratio 0.10
    s = compute_score(525, 500, 500, 500, 250)
    assert 9.45 <= s <= 9.55, f"expected ~9.50, got {s}"


def test_decimal_interpolation_ring_6_mid():
    """ratio = 0.55 sits in the middle of ring 5 (0.45-0.55) -> ~5.00."""
    # 0.55 * 250 = 137.5
    s = compute_score(637.5, 500, 500, 500, 250)
    assert 4.95 <= s <= 5.05, f"expected ~5.00, got {s}"


def test_decimal_interpolation_just_inside_edge():
    """ratio ~0.99 -> just inside ring 0 band (0.95-1.00) -> ~0.20."""
    s = compute_score(747.5, 500, 500, 500, 250)
    assert 0.10 <= s <= 0.30, f"expected ~0.20, got {s}"


def test_off_center_x_y():
    """Diagonal distance is computed via hypot, not Manhattan."""
    s = compute_score(0, 0, 500, 500, 250)
    # ratio = sqrt(500^2+500^2)/250 = sqrt(2) ~ 1.414 -> miss
    assert s == 0.00


def test_rings_table_has_eleven_entries():
    assert len(RINGS) == 11


def test_score_rounded_to_two_decimals():
    """Every score must have at most 2 decimal places (no truncation to 1)."""
    s = compute_score(525, 500, 500, 500, 250)
    assert round(s, 2) == s
    # A position that should interpolate to 9.80 at 2-decimal precision
    s2 = compute_score(517.5, 500, 500, 500, 250)  # ratio 0.07
    assert abs(s2 - 9.80) < 0.01, f"expected 9.80 at ratio 0.07, got {s2}"


# --- score_all_bullets (batch) ---

def test_score_all_bullets_returns_list():
    bullets = [(500, 500), (525, 500), (700, 500)]
    results = score_all_bullets(bullets, 500, 500, 250)
    assert len(results) == 3
    # (700,500) is at ratio 0.80 -> in ring 2 band (0.75-0.85) -> t=(0.80-0.75)/0.10=0.5 -> 3.0+0.5*(2.0-3.0)=2.50
    assert [r["score"] for r in results] == [10.00, pytest.approx(9.50, abs=0.05), 2.50]


# --- score_bullets_from_detection (high-level) ---

def test_score_from_detection_with_calibration():
    """If calibration is provided, scoring uses the calibrated center/radius."""
    # calibration dict: center (500, 500), radius 250, no homography
    calib = {"cx": 500.0, "cy": 500.0, "radius": 250.0, "homography": None}
    scored = score_bullets_from_detection([(500, 500), (525, 500)], calib)
    assert scored[0]["score"] == 10.00
    assert 9.45 <= scored[1]["score"] <= 9.55


def test_score_from_detection_without_calibration_returns_zero():
    """If no calibration (board not detected), every bullet scores 0.00."""
    scored = score_bullets_from_detection([(100, 100), (200, 200), (300, 300)], None)
    assert all(r["score"] == 0.00 for r in scored)
    assert len(scored) == 3


def test_score_from_detection_empty_list():
    """No bullets -> empty scored list."""
    calib = {"cx": 500.0, "cy": 500.0, "radius": 250.0, "homography": None}
    assert score_bullets_from_detection([], calib) == []


# --- total_score ---

def test_total_score_sums_and_rounds_to_2dp():
    res = [{"score": 5.123}, {"score": 3.456}, {"score": 0.0}]
    assert total_score(res) == 8.58


def test_total_score_empty():
    assert total_score([]) == 0.00


def test_total_score_all_zero():
    assert total_score([{"score": 0.0}, {"score": 0.0}]) == 0.00


# --- accuracy: real-world scoring example ---

def test_realistic_round_total():
    """Simulate a real 5-shot round on a centered target."""
    bullets = [
        (320, 320),    # dead center  -> 10.00
        (350, 320),    # ratio 0.12   -> ring 9 band -> 9.30
        (380, 320),    # ratio 0.24   -> ring 8 band -> 8.10
        (450, 320),    # ratio 0.52   -> ring 6 band -> 5.30
        (520, 320),    # ratio 0.80   -> ring 2 band -> 2.50
    ]
    scored = score_all_bullets(bullets, 320, 320, 250)
    total = total_score(scored)
    assert scored[0]["score"] == 10.00
    assert 9.0 <= scored[1]["score"] <= 9.5
    assert 8.0 <= scored[2]["score"] <= 8.5
    assert 5.0 <= scored[3]["score"] <= 5.5
    assert 2.0 <= scored[4]["score"] <= 2.5
    # Total: 10.00 + 9.30 + 8.10 + 5.30 + 2.50 = 35.20
    assert 35.0 <= total <= 35.5, f"expected ~35.20, got {total}"