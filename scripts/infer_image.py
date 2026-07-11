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
from src.utils.visualizer import annotate_detection


def main(source: str, weights: str, conf: float, debug_calib: bool = False):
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
        image=image,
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

    calib_src  = calib.get("source", "unknown")
    has_hom    = calib.get("homography") is not None
    tilt_note  = " (tilt-corrected)" if has_hom else " (no tilt correction)"

    print(f"\n🎯 Bullet holes detected: {len(bullet_holes)}")
    print(f"   Calibration source : {calib_src}{tilt_note}")
    print(f"   Center  : ({calib['cx']:.1f}, {calib['cy']:.1f})")
    print(f"   Radius  : {calib['radius']:.1f} px")
    for r in scored:
        conf_str = f"  conf={r['confidence']:.2f}" if r['confidence'] is not None else ""
        flag = "  ⚠️ LOW CONFIDENCE" if (r['confidence'] is not None and r['confidence'] < 0.5) else ""
        print(f"  Hole #{r['id']}: {r['bullet']} -> Ring {r['ring']}  Score {r['score']:.2f}{conf_str}{flag}")
    print(f"\n  📊 Total: {total:.2f} pts")

    # Save annotated image using the visualizer (numbered labels + optional calib circles)
    src_path = Path(source)
    out_path = src_path.with_name(src_path.stem + "_scored" + src_path.suffix)
    annotated = annotate_detection(
        image, out, scored=scored, total=total,
        calibration=calib, debug_calib=debug_calib,
    )
    cv2.imwrite(str(out_path), annotated)
    print(f"\n  💾 Saved: {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source",      required=True,  help="Path to input image")
    ap.add_argument("--weights",     default="models/weights/best.pt")
    ap.add_argument("--conf",        type=float, default=0.4)
    ap.add_argument("--debug-calib", action="store_true",
                    help="Draw calibration circles on the output image")
    args = ap.parse_args()
    main(args.source, args.weights, args.conf, debug_calib=args.debug_calib)