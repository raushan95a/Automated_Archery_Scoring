"""
board_calibrator.py — Determines board center (cx, cy) and scoring radius
from the detected target_board bounding box / polygon.

Calibration source: target_board ONLY.

Earlier versions of this file also supported calibrating from `black_contour`
using a hardcoded BLACK_CONTOUR_OUTER_RATIO (0.35) to convert its radius into
a full-board radius. That ratio was never verified against the actual
target's printed spec and produced silently wrong scores. Rather than ship
an unverified constant, calibration now uses target_board exclusively, which
needs no ratio guess: detecting it directly gives the full scoring radius.

black_contour detections are still returned by the detector (useful for
QA/visualization — e.g. drawing the inner boundary), but are no longer used
to compute scores.

Calibration priority:
    1. target_board polygon → fit ellipse → build a dewarp homography +
       (cx, cy, full scoring radius) so a tilted board scores as if straight-on.
    2. target_board bbox    → center + radius from the larger bbox axis
       (max(w,h)/2 — a tilted circle photographs as an ellipse, and the
       longer axis is the better estimate of the true radius).

Returns a calibration dict {'cx','cy','radius','homography'} or None if
target_board was not detected.
"""

from typing import Optional, Tuple, Dict, Any

import numpy as np
import cv2


def _fit_ellipse(polygon: np.ndarray) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], float]]:
    """
    polygon: Nx2 array of (x, y) points.
    Returns cv2.fitEllipse output: ((cx, cy), (minor_axis, major_axis), angle_deg), or None.
    """
    if polygon is None or len(polygon) < 5:
        return None
    pts = np.asarray(polygon, dtype=np.float32)
    try:
        ellipse = cv2.fitEllipse(pts)  # ((cx, cy), (minor, major), angle)
    except cv2.error:
        return None
    return ellipse


def _build_dewarp_homography(
    ellipse,
) -> Optional[Tuple[np.ndarray, Tuple[float, float], float]]:
    """
    Build a 3x3 homography that maps points on a tilted ellipse onto a
    centered circle, removing perspective squash.

    cv2.fitEllipse returns (center, (minor_axis, major_axis), angle_deg)
    where angle_deg is the rotation of the MAJOR axis from vertical (+y).
    To align the major axis with +x (so the minor axis lines up with +y for
    scaling), the rotation needed is (angle_deg - 90), not -angle_deg.
    """
    (cx, cy), (minor_axis, major_axis), angle_deg = ellipse
    if minor_axis <= 0 or major_axis <= 0:
        return None

    target_radius = major_axis / 2.0
    scale_y = major_axis / minor_axis  # stretch the squashed axis back out
    rot_to_x = np.deg2rad(angle_deg - 90.0)  # rotation that brings major axis onto +x

    # T1: translate center to origin
    # R1: rotate so the major axis aligns with +x (minor axis aligns with +y)
    # S :  scale y (now the minor/squashed axis) up to match the major axis
    # R2: rotate back
    # T2: translate origin back to (cx, cy)
    T1 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
    cos_a, sin_a = np.cos(-rot_to_x), np.sin(-rot_to_x)
    R1 = np.array([[ cos_a, -sin_a, 0], [sin_a,  cos_a, 0], [0, 0, 1]])
    S = np.array([[1, 0, 0], [0, scale_y, 0], [0, 0, 1]])
    cos_b, sin_b = np.cos(rot_to_x), np.sin(rot_to_x)
    R2 = np.array([[cos_b, -sin_b, 0], [sin_b,  cos_b, 0], [0, 0, 1]])
    T2 = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]])

    homography = T2 @ R2 @ S @ R1 @ T1
    return homography, (cx, cy), target_radius


def _bbox_calibration(
    box: Tuple[float, float, float, float],
) -> Optional[Dict[str, Any]]:
    """
    Convert a detected target_board bbox tuple (cx, cy, w, h) to calibration.

    Uses the larger bbox axis as the radius. A tilted circular target
    photographs as an ellipse; min(w, h) underestimates the true radius,
    so max(w, h) is used instead.
    """
    cx, cy, w, h = box
    if w <= 0 or h <= 0:
        return None
    radius = max(w, h) / 2.0
    return {
        "cx": float(cx),
        "cy": float(cy),
        "radius": float(radius),
        "homography": None,
    }


def calibrate(
    board: Optional[Tuple[float, float, float, float]] = None,
    black_contour: Optional[Tuple[float, float, float, float]] = None,
    board_polygon: Optional[np.ndarray] = None,
    black_contour_polygon: Optional[np.ndarray] = None,
) -> Optional[Dict[str, Any]]:
    """
    Returns a calibration dict:
      {
        'cx': float, 'cy': float, 'radius': float,
        'homography': 3x3 np.ndarray or None,
      }
    or None if target_board was not detected.

    Calibration uses target_board exclusively (see module docstring for why
    black_contour is intentionally not used). The black_contour and
    black_contour_polygon parameters are accepted for call-signature
    compatibility with the rest of the pipeline (detector.py output) but are
    not used in score computation.

    Source priority: target_board polygon (tilt-corrected) > target_board bbox.
    """
    ellipse = _fit_ellipse(board_polygon)

    if ellipse is not None:
        built = _build_dewarp_homography(ellipse)
        if built is not None:
            homography, (cx, cy), radius = built
            return {"cx": cx, "cy": cy, "radius": radius, "homography": homography}

    # Fallback: no usable polygon - use bbox center/radius, no perspective correction.
    if board is not None:
        return _bbox_calibration(board)

    return None


def correct_point(x: float, y: float, homography: np.ndarray) -> Tuple[float, float]:
    """Maps a single (x, y) pixel coordinate through the dewarp homography."""
    pt = np.array([x, y, 1.0])
    warped = homography @ pt
    w = warped[2]
    return warped[0] / w, warped[1] / w
