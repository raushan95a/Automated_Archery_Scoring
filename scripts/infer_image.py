"""
infer_image.py — Run detection + scoring on a single image.
Usage: python scripts/infer_image.py --source path/to/image.jpg
"""

import argparse
import sys
from pathlib import Path

# Make the project root importable so `src.*` works regardless of CWD.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from src.detection.detector import BulletDetector
from src.scoring.board_calibrator import calibrate
from src.scoring.ring_scorer import score_bullets_from_detection, total_score


def main(source: str, weights: str, conf: float):
    image = cv2.imread(source)
    if image is None:
        print(f"❌ Could not read image: {source}")
        return

    detector = BulletDetector(weights=weights, conf=conf)
    out = detector.detect(image)

    bullet_holes = out["bullet_holes"]
    calib = calibrate(
        out["board"], out["black_contour"],
        board_polygon=out["board_polygon"],
        black_contour_polygon=out["black_contour_polygon"],
    )

    if calib is None:
        print("⚠️  Neither target_board nor black_contour detected. "
              "Adjust camera angle or lower --conf threshold.")
        return

    scored = score_bullets_from_detection(
        bullet_holes, calib,
        confidences=out["bullet_hole_confidences"],
    )
    total = total_score(scored)

    has_homography = calib.get("homography") is not None
    # Calibration is target_board only (see board_calibrator.py docstring for why
    # black_contour is detected but intentionally not used for scoring).
    calib_src = "target_board" if out["board"] else "none"
    tilt_note = " (tilt-corrected via ellipse homography)" if has_homography else \
               " (no tilt correction - straight-on / bbox fallback)"

    print(f"\n🎯 Bullet holes detected: {len(bullet_holes)}")
    print(f"   Calibration source : {calib_src}{tilt_note}")
    for r in scored:
        conf_str = f"  conf={r['confidence']:.2f}" if r['confidence'] is not None else ""
        flag = "  ⚠️ LOW CONFIDENCE" if (r['confidence'] is not None and r['confidence'] < 0.5) else ""
        print(f"  Hole #{r['id']}: {r['bullet']} -> Ring {r['ring']}  Score {r['score']:.2f}{conf_str}{flag}")
    print(f"\n  📊 Total: {total:.2f} pts")

    # Save annotated image next to source (matches the README's expected behavior)
    src_path = Path(source)
    out_path = src_path.with_name(src_path.stem + "_scored" + src_path.suffix)
    out["raw_results"].save(filename=str(out_path))
    print(f"\n  💾 Saved: {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--weights", default="models/weights/best.pt")
    ap.add_argument("--conf", type=float, default=0.4)
    args = ap.parse_args()
    main(args.source, args.weights, args.conf)