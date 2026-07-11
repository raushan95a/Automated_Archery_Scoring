# 🎯 Bullet Hole Detection — AI Scoring System

> **Internship Project** | Object Detection + Computer Vision | Automated Shooting-Target Scoring  
> **Model:** YOLOv11s | **Score Range:** 0.00 – 10.00 (2 decimals) | **Language:** Python 3.10+

---

## 📌 Overview

This project automates shooting-target scoring by:
1. Detecting the **target board** (and its precise inner boundary, `black_contour`) using YOLOv11
2. Detecting every **bullet hole** on the board
3. Calculating the **distance** from each hole to the calibrated center
4. Mapping that distance to a **decimal score (0.00–10.00)** using an 11-zone ring model
5. Returning an **annotated image** with scores overlaid + total score

No more manual judging. No human error. Real-time results, accurate to two decimal places.

---

## 🎯 Scoring Standard (11-Zone Target, 0–10)

| Ring | Score Range |
|------|-------------|
| 10 (bullseye) | 10.00 |
| 9  | 9.00 – 9.99 |
| 8  | 8.00 – 8.99 |
| 7  | 7.00 – 7.99 |
| 6  | 6.00 – 6.99 |
| 5  | 5.00 – 5.99 |
| 4  | 4.00 – 4.99 |
| 3  | 3.00 – 3.99 |
| 2  | 2.00 – 2.99 |
| 1  | 1.00 – 1.99 |
| 0 / Miss | 0.00 – 0.99 |

> Score uses **linear interpolation** within each ring band — a hole hitting the inner edge of ring 7's band scores closer to `8.00`, one near the outer edge scores closer to `7.00`.

---

## 🗂️ Dataset

**Source:** [Bullet hole object detection](https://universe.roboflow.com/project-bat-bullet-hole-detection/bullet-hole-object-detection) by Project bat bullet hole detection — Roboflow Universe

- 1.2k real shooting-range images
- Backed by published research (MDPI: *"Application of YOLOv8 and Detectron2 for Bullet Hole Detection and Score Calculation from Shooting Cards"*)
- Raw classes (13): `Target`, `black_contour`, `Bullet_0` ... `Bullet_10`

### ⚠️ Required Class Merge Before Training

The raw `Bullet_0`...`Bullet_10` classes are **score-ring labels** (e.g. `Bullet_7` = "hole landed in the 7-point ring"), not separate object types. Since this project scores by **position** (2-decimal precision), not by discrete class, all 11 of these get merged into a single class: `bullet_hole`.

**Final classes used for training:**
```yaml
0: bullet_hole       # merged from Bullet_0..Bullet_10
1: target_board      # from raw class "Target"
2: black_contour      # from raw class "black_contour" — used for precise center calibration
```

👉 Full merge steps: [`docs/dataset_guide.md`](docs/dataset_guide.md) — do this in Roboflow before exporting your training set.

---

## 🧠 Why YOLOv11s?

| Factor | Reason |
|--------|--------|
| Small object detection | Bullet holes are tiny — YOLOv11 multi-scale FPN handles them well |
| Speed | ~60 FPS on GPU → supports live camera feeds |
| Accuracy | Best mAP among real-time detectors as of 2024 |
| Easy fine-tuning | 3 lines of code to start training on custom data |
| Export options | ONNX, TensorRT, CoreML for deployment anywhere |

Model size options: `yolo11n` (fastest) → `yolo11s` ✅ → `yolo11m` (most accurate)

---

## 📁 Project Structure

```
bullet-scoring-ai/
│
├── data/
│   ├── raw/                         # Original collected images & videos
│   ├── annotated/                   # Roboflow-exported labeled dataset (post class-merge)
│   │   ├── images/
│   │   │   ├── train/               # 80% of dataset
│   │   │   ├── val/                 # 10% of dataset
│   │   │   └── test/                # 10% of dataset
│   │   └── labels/
│   │       ├── train/               # YOLO .txt label files
│   │       ├── val/
│   │       └── test/
│   └── test_images/                 # Quick demo images
│
├── models/
│   ├── weights/
│   │   ├── yolo11s.pt               # Pretrained YOLOv11s base weights
│   │   └── best.pt                  # Your fine-tuned checkpoint (after training)
│   └── configs/
│       ├── bullet_scoring.yaml      # Dataset paths + class names (3 classes)
│       └── train_config.yaml        # Hyperparameters for training
│
├── src/
│   ├── detection/
│   │   ├── __init__.py
│   │   ├── detector.py              # YOLOv11 inference wrapper class (BulletDetector)
│   │   ├── tracker.py               # Multi-hole tracking across video frames
│   │   └── preprocessor.py          # Resize, normalize, lens undistortion
│   │
│   ├── scoring/
│   │   ├── __init__.py
│   │   ├── ring_scorer.py           # Core: (x,y) → decimal score 0.00–10.00
│   │   ├── board_calibrator.py      # Center/radius: prefers black_contour, falls back to target_board
│   │   └── score_aggregator.py      # Per-round totals, leaderboard, summary
│   │
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── visualizer.py            # Draw rings, boxes, score labels on image
│   │   ├── camera.py                # Webcam / RTSP stream handler
│   │   └── logger.py                # Logging setup (file + console)
│   │
│   └── api/
│       ├── __init__.py
│       ├── app.py                   # FastAPI REST app
│       └── schemas.py               # Pydantic request/response models
│
├── notebooks/
│   ├── 01_data_exploration.ipynb    # Visualize dataset, class distribution
│   ├── 02_model_training.ipynb      # Train + monitor loss curves
│   ├── 03_evaluation_metrics.ipynb  # mAP, precision, recall, confusion matrix
│   └── 04_demo_inference.ipynb      # End-to-end demo with sample images
│
├── results/
│   ├── images/                      # Scored + annotated output images
│   ├── videos/                      # Scored output videos
│   └── logs/                        # Training run metrics (MLflow / W&B)
│
├── docs/
│   ├── architecture.md              # System design diagrams
│   ├── dataset_guide.md             # Roboflow class-merge walkthrough ✅
│   └── api_reference.md             # REST API endpoint docs
│
├── tests/
│   ├── test_detector.py
│   ├── test_scorer.py
│   └── test_api.py
│
├── scripts/
│   ├── train.py                     # Launch YOLOv11 training
│   ├── evaluate.py                  # Run mAP + scoring accuracy report
│   ├── infer_image.py               # Single image → scored output
│   └── infer_video.py               # Video / live webcam scoring
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🗓️ Step-by-Step Setup Guide

Follow every step in order. Do not skip.

---

### ✅ STEP 1 — Set Up Your Computer (Prerequisites)

**1a. Install Python 3.10+**
```bash
python --version    # must show 3.10 or higher
# If not installed → https://python.org/downloads
# ✅ During install on Windows: check "Add Python to PATH"
```

**1b. Install Git**
```bash
git --version
# If not: https://git-scm.com/downloads
```

**1c. Install VS Code (recommended editor)**
- Download: https://code.visualstudio.com
- Install extensions: **Python**, **Jupyter**

**1d. (Optional but recommended) Install CUDA for GPU training**
- NVIDIA GPU only
- CUDA 11.8+: https://developer.nvidia.com/cuda-downloads
- cuDNN: https://developer.nvidia.com/cudnn

> ⚠️ No GPU → training runs on CPU (much slower, ~10x). Still works for learning.

---

### ✅ STEP 2 — Clone the Project & Create Virtual Environment

```bash
git clone https://github.com/your-username/bullet-scoring-ai.git
cd bullet-scoring-ai

python -m venv venv

# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

---

### ✅ STEP 3 — Install All Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Verify:
```bash
python -c "from ultralytics import YOLO; print('YOLOv11 ready ✅')"
python -c "import cv2; print('OpenCV ready ✅')"
python -c "import torch; print('PyTorch ready ✅')"
```

---

### ✅ STEP 4 — Download Pretrained YOLOv11 Weights

```bash
python -c "from ultralytics import YOLO; YOLO('yolo11s.pt')"
mv yolo11s.pt models/weights/
```

For higher accuracy (needs more compute):
```bash
python -c "from ultralytics import YOLO; YOLO('yolo11m.pt')"
mv yolo11m.pt models/weights/
```

---

### ✅ STEP 5 — Get the Dataset

**Primary source (recommended):**
[Bullet hole object detection](https://universe.roboflow.com/project-bat-bullet-hole-detection/bullet-hole-object-detection) — 1.2k images, real shooting-range photos.

1. Open the dataset link → sign in to Roboflow (free)
2. Click **Fork** to copy it into your own workspace
3. Continue to **Step 6** before exporting — you must merge classes first

**Supplement (optional, for more variety):**
- Shoot your own 100–200 photos of targets at varied distances/lighting
- Other Roboflow bullet-hole datasets (smaller, less documented): `andrew-crook/bullet-hole`, `minimaxer-t1ljj/bullet-hole-t969z`

---

### ✅ STEP 6 — Merge Classes (Critical — Do Not Skip)

Full detailed walkthrough: [`docs/dataset_guide.md`](docs/dataset_guide.md)

**Quick summary:**
1. In your forked Roboflow project → **Dataset** tab → **Classes**
2. Rename every `Bullet_0`, `Bullet_1`, ... `Bullet_10` → **`bullet_hole`** (Roboflow auto-merges same-named classes)
3. Leave `Target` and `black_contour` unchanged
4. Click **Generate New Version**
5. Export → format **YOLOv8** (compatible with YOLOv11) → confirm exactly **3 classes** remain
6. Download → extract into `data/annotated/`

Your `data/annotated/` should now look like:
```
data/annotated/
├── images/
│   ├── train/   ← ~960 images (80%)
│   ├── val/     ← ~120 images (10%)
│   └── test/    ← ~120 images (10%)
└── labels/
    ├── train/   ← .txt file for each image
    ├── val/
    └── test/
```

**Label file format (YOLO):**
```
# data/annotated/labels/train/image001.txt
# class  cx     cy     width  height   (all 0.0–1.0 normalized)
  0      0.512  0.489  0.018  0.019    ← bullet_hole
  0      0.623  0.341  0.017  0.020    ← bullet_hole
  1      0.500  0.500  0.950  0.940    ← target_board
  2      0.500  0.500  0.420  0.415    ← black_contour
```

---

### ✅ STEP 7 — Configure Dataset YAML

Already set up at `models/configs/bullet_scoring.yaml`:

```yaml
path: ../../data/annotated

train: images/train
val:   images/val
test:  images/test

nc: 3
names:
  0: bullet_hole
  1: target_board
  2: black_contour
```

Verify paths are correct:
```bash
python -c "
import yaml, os
cfg = yaml.safe_load(open('models/configs/bullet_scoring.yaml'))
train_path = os.path.join(cfg['path'], cfg['train'])
print('Train path exists:', os.path.exists(train_path))
print('Images found:', len(os.listdir(train_path)))
"
```

---

### ✅ STEP 8 — Train the Model

```bash
python scripts/train.py
```

Or with custom parameters:
```bash
python -c "
from ultralytics import YOLO
model = YOLO('models/weights/yolo11s.pt')
model.train(
    data='models/configs/bullet_scoring.yaml',
    epochs=100,
    imgsz=640,
    batch=16,          # reduce to 8 if out of GPU memory
    patience=20,
    project='results/logs',
    name='bullet_run1',
    save=True,
    plots=True,
)
"
```

**What to expect during training:**
```
Epoch  1/100   loss: 3.21   mAP50: 0.14
Epoch 10/100   loss: 1.79   mAP50: 0.48
Epoch 50/100   loss: 0.69   mAP50: 0.81
Epoch 100/100  loss: 0.47   mAP50: 0.91   ← good result
```

| Hardware | Time for 100 epochs |
|----------|---------------------|
| NVIDIA GPU (RTX 3060+) | ~30–60 minutes |
| CPU only | ~6–12 hours |

Copy best weights:
```bash
cp results/logs/bullet_run1/weights/best.pt models/weights/best.pt
```

---

### ✅ STEP 9 — Evaluate the Model

```bash
python -c "
from ultralytics import YOLO
model = YOLO('models/weights/best.pt')
metrics = model.val(data='models/configs/bullet_scoring.yaml')
print('mAP50:', metrics.box.map50)
print('mAP50-95:', metrics.box.map)
"
```

| Metric | What it means | Target |
|--------|---------------|--------|
| mAP50 | Detection accuracy at 50% overlap | > 0.85 |
| Precision | Of all detections, % correct | > 0.85 |
| Recall | Of all real holes, % found | > 0.85 |

If accuracy is low:
- Add more training images / verify merge in Step 6 was applied correctly
- Check annotation quality (tight boxes around holes?)
- Train for more epochs
- Try `yolo11m.pt` instead of `yolo11s.pt`

---

### ✅ STEP 10 — Run Inference on a Single Image

```bash
python scripts/infer_image.py \
  --source data/test_images/target1.jpg \
  --weights models/weights/best.pt \
  --conf 0.4
```

**Expected terminal output:**
```
🎯 Bullet holes detected: 5
  Hole 1: (312, 298) -> Score 9.74
  Hole 2: (421, 356) -> Score 6.28
  Hole 3: (289, 401) -> Score 4.83
  Hole 4: (334, 312) -> Score 8.31
  Hole 5: (510, 290) -> Score 3.15

  📊 Total: 32.31 pts
  💾 Saved: data/test_images/target1_scored.jpg
```

---

### ✅ STEP 11 — Run Live Webcam / Video Scoring

```bash
python scripts/infer_video.py --source 0                            # webcam
python scripts/infer_video.py --source data/raw/round1.mp4          # video file
python scripts/infer_video.py --source rtsp://192.168.1.10:554/stream  # IP camera
```

Controls: `Q` to quit, `S` to save current frame.

---

### ✅ STEP 12 — Start the REST API

```bash
uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000
```

| Method | URL | Description |
|--------|-----|-------------|
| GET | `/` | Health check |
| POST | `/score` | Upload image → get scores |
| GET | `/docs` | Interactive API docs (Swagger) |

```bash
curl -X POST http://localhost:8000/score \
  -F "file=@data/test_images/target1.jpg" \
  | python -m json.tool
```

**Sample response:**
```json
{
  "bullets_detected": 5,
  "scores": [9.74, 6.28, 4.83, 8.31, 3.15],
  "total_score": 32.31,
  "annotated_image_url": "/results/images/target1_scored.jpg"
}
```

---

### ✅ STEP 13 — Run Tests

```bash
pytest tests/ -v
pytest tests/test_scorer.py -v
```

Expected output:
```
tests/test_scorer.py::test_bullseye_scores_10 PASSED
tests/test_scorer.py::test_miss_scores_0 PASSED
tests/test_scorer.py::test_decimal_precision PASSED
tests/test_detector.py::test_detection_returns_dict PASSED
```

---

## 🏗️ System Architecture (Full Pipeline)

```
📷 Input (image / webcam / video)
          │
          ▼
┌─────────────────────┐
│   Preprocessor       │  resize to 640×640, normalize, undistort lens
└─────────────────────┘
          │
          ▼
┌─────────────────────┐
│   YOLOv11s            │  detects: bullet_hole (0), target_board (1), black_contour (2)
│   detector.py         │  output: bounding boxes + confidence scores
└─────────────────────┘
          │
   ┌──────┼──────────┐
   ▼      ▼          ▼
[holes] [board]  [black_contour]
   │       └──────┬───────┘
   │              ▼
   │   ┌──────────────────────┐
   │   │  Board Calibrator     │  prefer black_contour center/radius,
   │   │  board_calibrator.py  │  fall back to target_board if absent
   │   └──────────────────────┘
   │              │
   └──────┬───────┘
          ▼
┌─────────────────────┐
│   Ring Scorer         │  dist = √((hx-cx)²+(hy-cy)²)
│   ring_scorer.py       │  ratio = dist / radius
│                       │  score = interpolate(ratio) → 0.00–10.00
└─────────────────────┘
          │
          ▼
┌─────────────────────┐
│  Score Aggregator     │  per-hole scores, round total
└─────────────────────┘
          │
          ▼
┌─────────────────────┐
│   Visualizer           │  draw rings, boxes, score labels, total on image
└─────────────────────┘
          │
          ▼
📤 Output (annotated image / JSON API response / live display)
```

---

## 📈 Scoring Logic (2-Decimal Interpolation)

```python
# ring_scorer.py — how decimal scores work
def compute_score(bullet_x, bullet_y, board_cx, board_cy, board_radius):
    dist  = sqrt((bullet_x - board_cx)**2 + (bullet_y - board_cy)**2)
    ratio = dist / board_radius    # 0.0 = center, 1.0 = board edge

    # Within each ring band -> linear interpolation
    # Example: ratio=0.20 is partway through ring 9's band (0.15-0.25)
    # -> t = (0.20 - 0.15) / (0.25 - 0.15) = 0.5
    # -> score = 10.00 + 0.5 * (9.00 - 10.00) = 9.50

    if ratio > 1.0: return 0.00    # complete miss
```

**Example scores:**
| Hole position | Dist/Radius | Score |
|----------------|-------------|-------|
| Dead center | 0.00 | **10.00** |
| Edge of ring 10 | 0.05 | **10.00** |
| Middle of ring 9 | 0.10 | **9.50** |
| Middle of ring 6 | 0.50 | **6.50** |
| Just inside board edge | 0.99 | **0.10** |
| Outside board | > 1.00 | **0.00** |

---

## ⚙️ Tech Stack & Architecture Component Roles

The system is built on a modern AI and Computer Vision stack to achieve real-time, high-precision shooting-target scoring:

*   **Deep Learning Detector: YOLOv11 (Ultralytics)**
    *   *Role*: The core neural network model responsible for object detection. It is trained on three custom classes: `bullet_hole`, `target_board`, and `black_contour`. It runs forward inference to localize objects and produces bounding boxes, class scores, and segmentation polygon masks (if trained with a `-seg` head).
*   **Computer Vision Engine: OpenCV (cv2)**
    *   *Role*: Handles image preprocessing, geometry, and final visualization rendering. It isolates target regions, runs **Otsu's thresholding** to segment dark areas, fits sub-pixel **ellipses** to contours, builds **3x3 Homography matrices** to correct for camera perspective tilt, and draws debug overlay lines (warped circles/ellipses, crosshairs, and score tags).
*   **Deep Learning Runtime: PyTorch**
    *   *Role*: Serves as the tensor execution backend for YOLOv11. It facilitates GPU/CUDA acceleration for fast real-time inference (up to ~60 FPS) and handles standard CPU fallbacks.
*   **Web Backend API: FastAPI & Uvicorn**
    *   *Role*: Powers the high-performance asynchronous REST API server. It exposes endpoints such as `/score` for target image uploads, executes the scoring pipeline, returns JSON response payloads, and automatically hosts interactive Swagger API docs (`/docs`).
*   **Web UI Frontend: HTML5 / CSS3 / Vanilla JavaScript**
    *   *Role*: A lightweight drag-and-drop web client interface that allows users to upload shooting cards, toggle visual calibration overlays (such as the "Debug Calibration" checkbox), and inspect score reports interactively in the browser.
*   **Dataset Management: Roboflow**
    *   *Role*: Hosts dataset versioning, augmentation, and image annotation pipelines. Sourced the project's 1.2k training images and performed the class re-mapping/merging (consolidating 13 raw classes into 3 main classes).
*   **Quality Assurance: Pytest**
    *   *Role*: Handles automated unit testing across scorer geometry, homography math, visualizer rendering, and FastAPI endpoint integrations.

---

## 🔧 Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: ultralytics` | Run `pip install -r requirements.txt` with venv active |
| `CUDA out of memory` | Reduce `batch=16` to `batch=8` or `batch=4` in train.py |
| Board/center not detected | Lower `conf` threshold: `--conf 0.25` |
| Score always 0.00 | Neither `target_board` nor `black_contour` detected — check annotations |
| Scores look like whole numbers only | You trained on raw `Bullet_0`...`Bullet_10` classes instead of merged `bullet_hole` — redo Step 6 |
| Training loss not going down | Check label files exist alongside images, and class merge was applied |
| `No module named src` | Run scripts from project root directory |

---

## 🗓️ Development Roadmap

| Phase | Task | Status |
|-------|------|--------|
| 1 | Prerequisites & project setup | 🔲 |
| 2 | Dataset sourced (Roboflow, 1.2k images) | ✅ |
| 3 | Class merge (`Bullet_0..10` → `bullet_hole`) | 🔲 |
| 4 | YOLOv11s fine-tuning | 🔲 |
| 5 | Model evaluation (mAP > 0.85) | 🔲 |
| 6 | Ring scoring logic (2-decimal) | ✅ Done |
| 7 | Board calibration (`black_contour` priority) | ✅ Done |
| 8 | Visualizer + annotated output | 🔲 |
| 9 | Single image inference script | ✅ Done |
| 10 | Live webcam pipeline | 🔲 |
| 11 | FastAPI REST endpoint | 🔲 |
| 12 | Tests | 🔲 |
| 13 | Final demo + internship report | 🔲 |

---

## 📄 License

MIT License — Free for educational and internship use.

---

## 👤 Author

**Your Name**  
Internship Project — [Company / College Name]  
[your.email@example.com]

---

> *"Precision at the target. Precision in the code."* 🎯
