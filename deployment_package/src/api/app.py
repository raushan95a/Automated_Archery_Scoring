"""
app.py — FastAPI REST app for bullet hole scoring.

Endpoints:
  GET  /         web UI (drag-drop + webcam + score panel)
  GET  /health   detailed health
  POST /score    upload image, get scores + annotated image
  GET  /docs     Swagger UI (auto)
  GET  /favicon.ico  inline SVG

Run:
    python -m uvicorn src.api.app:app --reload --host 127.0.0.1 --port 8000
"""

import sys
import time
import uuid
from pathlib import Path
from typing import Optional

# Make project root importable regardless of CWD
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from src.api.schemas import HealthResponse, ScoreResponse, BulletScore
from src.detection.detector import BulletDetector
from src.scoring.board_calibrator import calibrate
from src.scoring.ring_scorer import score_bullets_from_detection, total_score
from src.utils.visualizer import annotate_detection


# Resolve where to write annotated images
RESULTS_DIR = PROJECT_ROOT / "results" / "images"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# Lazy-load the detector so the app starts fast and model loading failures
# surface at /score time with a clean error.
_detector: Optional[BulletDetector] = None
_detector_meta: dict = {}


def get_detector(weights: str = "models/weights/best.pt", conf: float = 0.4) -> BulletDetector:
    global _detector, _detector_meta
    if _detector is None or _detector_meta.get("weights") != weights or _detector_meta.get("conf") != conf:
        weights_path = Path(weights)
        if not weights_path.is_absolute():
            weights_path = PROJECT_ROOT / weights
        if not weights_path.exists():
            raise HTTPException(
                status_code=503,
                detail=f"Model weights not found at {weights_path}. Train a model first.",
            )
        _detector = BulletDetector(weights=str(weights_path), conf=conf)
        _detector_meta = {"weights": str(weights_path), "conf": conf}
    return _detector


app = FastAPI(
    title="Bullet Hole Scoring API",
    description="Detect bullet holes on a shooting target and return 2-decimal scores (0.00-10.99).",
    version="1.0.0",
)

# Serve the web UI, if present. These directories are not part of the core
# pipeline (detection/scoring) and may not exist yet — mounting them
# conditionally means the API still starts and /score still works even
# before a UI has been built.
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

if _STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def root():
    """Serve the web UI if it exists, otherwise redirect to the API docs."""
    index_path = _TEMPLATES_DIR / "index.html"
    if index_path.is_file():
        return FileResponse(index_path, media_type="text/html")
    return Response(
        content=(
            "<html><body style='font-family:sans-serif;padding:2rem'>"
            "<h2>Bullet Hole Scoring API</h2>"
            "<p>No web UI found at templates/index.html.</p>"
            "<p>See <a href='/docs'>/docs</a> for the interactive API, "
            "or POST an image to <code>/score</code>.</p>"
            "</body></html>"
        ),
        media_type="text/html",
    )


_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<rect width="64" height="64" rx="12" fill="#22c55e"/>'
    '<circle cx="32" cy="32" r="20" fill="#facc15"/>'
    '<circle cx="32" cy="32" r="12" fill="#ef4444"/>'
    '<circle cx="32" cy="32" r="6" fill="#000"/>'
    '</svg>'
)


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    """Inline SVG favicon (no extra round-trip to /static)."""
    return Response(content=_FAVICON_SVG, media_type="image/svg+xml")


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        model=_detector_meta.get("weights", "(not loaded)"),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )


@app.post("/score", response_model=ScoreResponse)
async def score(
    file: UploadFile = File(..., description="Image file (jpg/png)"),
    conf: Optional[float] = Form(None, description="Confidence threshold (ignored, fixed at 0.4 internally)"),
    weights: str = Form("models/weights/best.pt"),
    debug_calib: bool = Form(False, description="Overlay calibration circles for visual accuracy check"),
):
    """
    Upload an image → get a list of bullet-hole scores + a link to the annotated image.
    """
    if file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(status_code=400, detail=f"Unsupported content type: {file.content_type}")

    raw = await file.read()
    np_arr = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Could not decode image")

    fixed_conf = 0.4
    try:
        detector = get_detector(weights=weights, conf=fixed_conf)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model load failed: {e}")

    t0 = time.time()
    out = detector.detect(image)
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
    total = total_score(scored)

    # Save annotated image using our visualizer so each hole gets its
    # numbered label (#0, #1 …) drawn on the image — matching the score chips.
    # Pass calibration + debug_calib so optional debug circles are included.
    img_id = uuid.uuid4().hex[:12]
    out_name = f"api_score_{img_id}.jpg"
    out_path = RESULTS_DIR / out_name
    try:
        annotated_img = annotate_detection(
            image, out, scored=scored, total=total,
            calibration=calib, debug_calib=debug_calib,
        )
        ok = cv2.imwrite(str(out_path), annotated_img)
        if not ok:
            raise IOError(f"cv2.imwrite failed for {out_path}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Save failed: {e}")

    # Calibration source string (for the response)
    calib_src = None
    if out["black_contour"] is not None:
        calib_src = "black_contour"
    elif out["board"] is not None:
        calib_src = "target_board"

    bullets = [
        BulletScore(
            bullet_id=r["id"],
            x=int(r["bullet"][0]),
            y=int(r["bullet"][1]),
            score=r["score"],
            ring=r.get("ring", 0),
            confidence=r.get("confidence"),
        )
        for r in scored
    ]

    return ScoreResponse(
        bullets_detected=len(scored),
        scores=[r["score"] for r in scored],
        bullets=bullets,
        total_score=total,
        calibration=calib_src,
        annotated_image_url=f"/results/images/{out_name}",
    )


@app.get("/results/images/{filename}")
def get_annotated(filename: str):
    """Download a previously-generated annotated image."""
    safe = (RESULTS_DIR / filename).resolve()
    if not str(safe).startswith(str(RESULTS_DIR.resolve())):
        raise HTTPException(status_code=400, detail="Invalid path")
    if not safe.is_file():
        raise HTTPException(status_code=404, detail="Not found")
    return FileResponse(safe, media_type="image/jpeg")
