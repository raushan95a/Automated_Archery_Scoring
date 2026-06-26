"""
visualizer.py — Draw the target board, bullet holes, and per-hole labels on
the image for bullet-hole scoring.

Matches the actual pipeline output (detector.py / ring_scorer.py):
  detection_result keys: 'bullet_holes', 'board', 'black_contour', 'raw_results', ...
  scored result dicts:   {'id', 'bullet', 'score', 'ring', 'confidence'}

Two entry points:
  - annotate_detection(image, detection_result, scored, total): returns a BGR
    image with the board box, every hole labeled with its id/ring/score, and
    a total-score panel.
  - save_annotated(image, detection_result, scored, total, path): writes to disk.

Uses cv2 only — no extra dependencies.
"""

from __future__ import annotations

import os
from typing import Dict, Any, List, Optional, Tuple

import cv2
import numpy as np


# Ring number (0-10) -> display color (BGR), loosely matching the printed
# target's color bands (yellow bullseye -> red -> blue -> black -> white).
RING_COLOR_BGR = {
    10: (0, 215, 255),
    9:  (0, 215, 255),
    8:  (0, 0, 220),
    7:  (0, 0, 220),
    6:  (210, 130, 0),
    5:  (210, 130, 0),
    4:  (40, 40, 40),
    3:  (40, 40, 40),
    2:  (225, 225, 225),
    1:  (225, 225, 225),
    0:  (140, 140, 140),  # miss / outside board
}

LOW_CONFIDENCE_THRESHOLD = 0.5
"""Holes detected below this confidence get a distinct outline so a human
reviewer can spot-check them — useful for real-world deployments where a
borderline detection should not be scored without a second look."""


def _ring_color(ring: int) -> Tuple[int, int, int]:
    return RING_COLOR_BGR.get(int(round(ring)), (140, 140, 140))


def _draw_label(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_color: Tuple[int, int, int],
    fg_color: Tuple[int, int, int] = (0, 0, 0),
    pad: int = 4,
    font_scale: float = 0.5,
    thickness: int = 1,
) -> None:
    """Draw a filled rectangle behind the text, then the text on top."""
    (tw, th), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    x1 = max(0, x)
    y1 = max(0, y - th - pad)
    x2 = min(img.shape[1] - 1, x + tw + 2 * pad)
    y2 = min(img.shape[0] - 1, y + baseline + pad)
    cv2.rectangle(img, (x1, y1), (x2, y2), bg_color, -1)
    cv2.putText(
        img, text, (x + pad, y - 2),
        cv2.FONT_HERSHEY_SIMPLEX, font_scale, fg_color, thickness, cv2.LINE_AA,
    )


def draw_board(
    img: np.ndarray,
    board: Optional[Tuple[float, float, float, float]],
    color: Tuple[int, int, int] = (0, 200, 0),
    thickness: int = 2,
) -> None:
    """Draw a box around the detected target_board (cx, cy, w, h)."""
    if board is None:
        return
    cx, cy, w, h = board
    x1, y1 = int(cx - w / 2), int(cy - h / 2)
    x2, y2 = int(cx + w / 2), int(cy + h / 2)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
    _draw_label(img, "target_board", x1, y1, color, (0, 0, 0))


def draw_hole(
    img: np.ndarray,
    result: Dict[str, Any],
    radius: int = 7,
) -> None:
    """
    Draw one bullet hole: a filled circle colored by its ring, plus a label
    showing "#id  ring N  score". Low-confidence holes get a dashed-look
    outline (drawn as a slightly larger hollow circle) to flag for review.
    """
    cx, cy = int(result["bullet"][0]), int(result["bullet"][1])
    ring = result.get("ring", 0)
    score = result.get("score", 0.0)
    hole_id = result.get("id", -1)
    confidence = result.get("confidence")

    color = _ring_color(ring)
    cv2.circle(img, (cx, cy), radius, color, -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), radius, (0, 0, 0), 1, cv2.LINE_AA)

    if confidence is not None and confidence < LOW_CONFIDENCE_THRESHOLD:
        cv2.circle(img, (cx, cy), radius + 4, (0, 0, 255), 2, cv2.LINE_AA)

    conf_str = f"  c={confidence:.2f}" if confidence is not None else ""
    label = f"#{hole_id}  R{ring}  {score:.2f}{conf_str}"
    label_y = max(20, cy - radius - 6)
    _draw_label(img, label, cx + radius + 2, label_y, color, (0, 0, 0))


def draw_total(
    img: np.ndarray,
    total: float,
    scored: List[Dict[str, Any]],
) -> None:
    """Top-left total-score panel: count, total, and per-hole breakdown."""
    lines = [
        f"Holes: {len(scored)}",
        f"Total: {total:.2f}",
    ]
    if scored:
        breakdown = "  ".join(f"#{r['id']}:{r['score']:.2f}" for r in scored)
        if len(breakdown) > 60:
            breakdown = breakdown[:57] + "..."
        lines.append(breakdown)

    pad = 8
    line_h = 22
    panel_w = max(
        cv2.getTextSize(l, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0] for l in lines
    ) + 2 * pad
    panel_h = line_h * len(lines) + 2 * pad

    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    cv2.rectangle(img, (0, 0), (panel_w, panel_h), (255, 255, 255), 1)

    for i, line in enumerate(lines):
        y = pad + line_h * (i + 1) - 4
        cv2.putText(
            img, line, (pad, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
        )


def annotate_detection(
    image: np.ndarray,
    detection_result: Dict[str, Any],
    scored: Optional[List[Dict[str, Any]]] = None,
    total: Optional[float] = None,
    draw_board_box: bool = True,
) -> np.ndarray:
    """
    Render a fully annotated copy of the image.

    Args:
        image:            BGR numpy array (the original frame).
        detection_result: dict from BulletDetector.detect() — uses "board" key.
        scored:           list of per-hole result dicts from
                          ring_scorer.score_bullets_from_detection() /
                          score_all_bullets() — each has 'id','bullet','score','ring','confidence'.
                          If None, falls back to drawing raw "bullet_holes"
                          positions with no score/ring (id only).
        total:            optional total-score float for the top-left panel.
                          If None, computed from `scored`.
        draw_board_box:   if True, draws a box around the detected target_board.

    Returns:
        A new BGR numpy array (caller's input is not modified).
    """
    img = image.copy()
    board = detection_result.get("board")

    if draw_board_box:
        draw_board(img, board)

    if scored is None:
        # No scoring info available — still label each hole by index so
        # nothing is anonymous, even without a calibrated score.
        bullet_holes = detection_result.get("bullet_holes", [])
        scored = [
            {"id": i, "bullet": (bx, by), "score": 0.0, "ring": 0, "confidence": None}
            for i, (bx, by) in enumerate(bullet_holes)
        ]

    for result in scored:
        draw_hole(img, result)

    total = total if total is not None else round(sum(r.get("score", 0.0) for r in scored), 2)
    draw_total(img, total, scored)

    return img


def save_annotated(
    image: np.ndarray,
    detection_result: Dict[str, Any],
    path: str,
    scored: Optional[List[Dict[str, Any]]] = None,
    total: Optional[float] = None,
    draw_board_box: bool = True,
) -> str:
    """Annotate and save to disk. Returns the path written."""
    annotated = annotate_detection(image, detection_result, scored, total, draw_board_box)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    ok = cv2.imwrite(path, annotated)
    if not ok:
        raise IOError(f"cv2.imwrite failed for {path}")
    return path
