"""
train.py — Fine-tune YOLOv11-SEG on the bullet-hole dataset (segmentation).
Usage: python scripts/train.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO

MODEL   = "yolo11s-seg.pt"       # yolo11n-seg / yolo11s-seg / yolo11m-seg ...
DATA    = "models/configs/bullet_scoring.yaml"
EPOCHS  = 100
IMGSZ   = 640
BATCH   = 16
PROJECT = "results/logs"
NAME    = "bullet_yolo11_seg"


def _check_label_format(data_yaml: str) -> None:
    """
    Sanity-check that labels look like polygons (>5 values per line) rather
    than plain bounding boxes (5 values per line). The segmentation model
    needs polygons; plain boxes will silently produce a useless model.
    """
    import yaml, os
    with open(data_yaml, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    train_lbl = Path(cfg["path"]) / cfg["train"].replace("images", "labels")
    if not train_lbl.is_dir():
        raise FileNotFoundError(
            f"Expected label dir not found: {train_lbl}. "
            "Did you forget to merge classes (cell 2b) before training?"
        )
    polygon_count = 0
    bbox_count = 0
    for f in os.listdir(train_lbl):
        if not f.endswith(".txt"):
            continue
        with open(train_lbl / f) as fh:
            for line in fh:
                parts = line.strip().split()
                if not parts:
                    continue
                if len(parts) > 5:
                    polygon_count += 1
                else:
                    bbox_count += 1
        if polygon_count + bbox_count > 50:
            break

    if polygon_count == 0 and bbox_count > 0:
        raise RuntimeError(
            "Your dataset labels are still plain bounding boxes (5 values per line).\n"
            "The -seg model needs polygon annotations (>= 6 values per line).\n"
            "Re-export from Roboflow as **Instance Segmentation**, NOT Object Detection.\n"
            "See the markdown cell '3b. Dataset re-export required' for full steps."
        )


if __name__ == "__main__":
    _check_label_format(DATA)
    model = YOLO(MODEL)
    model.train(
        data=DATA,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        project=PROJECT,
        name=NAME,
        patience=20,         # early stopping
        save=True,
        plots=True,
    )
    print(f"\n✅ Training done. Best weights: {PROJECT}/{NAME}/weights/best.pt")