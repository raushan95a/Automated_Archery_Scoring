"""
infer_video.py — Live scoring from a webcam, video file, or RTSP stream.

Usage:
    python scripts/infer_video.py --source 0
    python scripts/infer_video.py --source path/to/round.mp4
    python scripts/infer_video.py --source rtsp://192.168.1.10:554/stream

Controls while running:
    Q     quit
    S     save current frame to results/images/
    P     pause / resume
"""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2

from src.detection.detector import BulletDetector
from src.scoring.board_calibrator import calibrate
from src.scoring.ring_scorer import score_bullets_from_detection, total_score


def parse_source(src: str):
    """Return an int for webcam indices, else the string path/URL."""
    if src.isdigit():
        return int(src)
    return src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True,
                    help="0 for webcam, path to video, or rtsp/http URL")
    ap.add_argument("--weights", default="models/weights/best.pt")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--save-dir", default="results/images")
    ap.add_argument("--no-display", action="store_true",
                    help="Disable cv2.imshow (useful for headless runs)")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="Stop after N frames (0 = run until Q)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(parse_source(args.source))
    if not cap.isOpened():
        print(f"❌ Cannot open source: {args.source}")
        sys.exit(1)

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"✅ Opened source: {args.source}  (input FPS ~ {fps_in:.1f})")

    detector = BulletDetector(weights=args.weights, conf=args.conf)
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    paused = False
    frame_idx = 0
    t0 = time.time()
    print("\nControls: Q=quit  S=save frame  P=pause\n")

    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    print("End of stream (or read error).")
                    break
                frame_idx += 1

                # Detect + calibrate + score
                out = detector.detect(frame)
                calib = calibrate(
                    out["board"], out["black_contour"],
                    board_polygon=out["board_polygon"],
                    black_contour_polygon=out["black_contour_polygon"],
                    image=frame,
                )
                scored = score_bullets_from_detection(
                    out["bullet_holes"], calib,
                    confidences=out["bullet_hole_confidences"],
                )
                total = total_score(scored)

                # Annotate (uses Ultralytics' built-in boxes)
                annotated = out["raw_results"].plot()

                # FPS overlay
                dt = time.time() - t0
                fps_now = frame_idx / dt if dt > 0 else 0.0
                cv2.putText(
                    annotated,
                    f"FPS: {fps_now:.1f}  Frame: {frame_idx}  Holes: {len(scored)}  Total: {total:.2f}",
                    (annotated.shape[1] - 480, annotated.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
                )

                if not args.no_display:
                    cv2.imshow("Bullet Hole Scoring", annotated)

                if args.max_frames and frame_idx >= args.max_frames:
                    print(f"Reached max-frames={args.max_frames}, stopping.")
                    break
            else:
                # When paused, show the same frame
                if 'annotated' in locals() and not args.no_display:
                    cv2.imshow("Bullet Hole Scoring", annotated)

            if not args.no_display:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), ord('Q')):
                    print("Quit.")
                    break
                if key in (ord('s'), ord('S')):
                    out_path = Path(args.save_dir) / f"video_frame_{frame_idx:06d}.jpg"
                    cv2.imwrite(str(out_path), annotated)
                    print(f"💾 Saved {out_path}")
                if key in (ord('p'), ord('P')):
                    paused = not paused
                    print("Paused." if paused else "Resumed.")
    finally:
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        dt = time.time() - t0
        if frame_idx:
            print(f"\nProcessed {frame_idx} frames in {dt:.1f}s ({frame_idx / dt:.1f} FPS)")


if __name__ == "__main__":
    main()
