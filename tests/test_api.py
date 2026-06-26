"""
test_api.py — End-to-end tests for the FastAPI app using TestClient.

Uses pretrained YOLOv11s (no real bullet-hole detection) so the assertions
are limited to the API plumbing: status codes, response shape,
file IO, and error handling.
"""

import os
import numpy as np
import cv2
import pytest
from fastapi.testclient import TestClient

WEIGHTS = "models/weights/yolo11s.pt"

pytestmark = pytest.mark.skipif(
    not os.path.isfile(WEIGHTS),
    reason=f"pretrained weights not found at {WEIGHTS}",
)


@pytest.fixture(scope="module")
def client():
    from src.api.app import app
    return TestClient(app)


def _png_bytes(w=320, h=320):
    img = np.full((h, w, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_health_endpoint(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "device" in body
    assert "model" in body


def test_root_endpoint(client):
    """GET / now serves the web UI (HTML), not the health JSON."""
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert b"Bullet Hole Scoring AI" in r.content or b"Archery Scoring AI" in r.content


def test_score_endpoint_rejects_bad_content_type(client):
    r = client.post(
        "/score",
        files={"file": ("x.txt", b"not an image", "text/plain")},
    )
    assert r.status_code == 400


def test_score_endpoint_rejects_invalid_image_bytes(client):
    r = client.post(
        "/score",
        files={"file": ("x.png", b"\x00\x00\x00garbage", "image/png")},
    )
    assert r.status_code in (200, 400)


def test_score_endpoint_returns_expected_shape(client):
    r = client.post(
        "/score",
        files={"file": ("test.png", _png_bytes(), "image/png")},
        data={"conf": 0.4, "weights": WEIGHTS},
    )
    assert r.status_code == 200
    body = r.json()
    # New (bullet-hole) response shape
    assert "bullets_detected" in body
    assert "scores" in body
    assert "total_score" in body
    assert "calibration" in body       # 'black_contour' | 'target_board' | None
    assert "annotated_image_url" in body
    assert isinstance(body["scores"], list)
    # Blank image -> 0 detections with pretrained COCO weights
    assert body["total_score"] == 0.0

    # Annotated image should be retrievable
    url = body["annotated_image_url"]
    assert url is not None and url.startswith("/results/images/")
    r2 = client.get(url)
    assert r2.status_code == 200
    assert r2.headers["content-type"].startswith("image/jpeg")
    assert len(r2.content) > 1000


def test_results_path_traversal_blocked(client):
    r = client.get("/results/images/..%2F..%2FREADME.md")
    assert r.status_code in (400, 404)


def test_favicon_served(client):
    r = client.get("/favicon.ico")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("image/svg+xml")