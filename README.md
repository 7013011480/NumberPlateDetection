# 🚗 ALPR — Automatic Licence Plate Recognition Service

A modular, production-ready FastAPI service that detects and reads vehicle licence plates from images.
Built to handle **blurry, dark, angled, and multi-coloured plates** across all vehicle types.

---

## ✨ Highlights

| Feature | Implementation |
|---|---|
| Dark / low-light images | CLAHE contrast enhancement |
| Blurry images | Non-local means denoising + Unsharp masking |
| Skewed / angled plates | Perspective warp correction (`cv2.warpPerspective`) |
| Plate detection | YOLOv8 (swappable model weights) |
| OCR | EasyOCR (deep-learning, far more robust than Tesseract) |
| OCR typo correction | Contextual letter/digit confusion fix (`O↔0`, `I↔1`, `S↔5`, `B↔8`) |
| Validation | Configurable regex pattern check |
| API | FastAPI with auto-generated Swagger docs |

---

## 📁 Project Structure

```
NumberPlateDetection/
├── app/
│   ├── main.py                   # FastAPI app + /detect endpoint
│   ├── config.py                 # All settings (env-variable driven)
│   ├── models/
│   │   └── schemas.py            # Pydantic response models
│   ├── pipeline/
│   │   ├── preprocessor.py       # CLAHE, denoise, unsharp mask
│   │   ├── detector.py           # YOLOv8 detection (swappable)
│   │   ├── perspective.py        # Perspective warp correction
│   │   ├── ocr.py                # EasyOCR text extraction
│   │   └── postprocessor.py      # Character correction + regex
│   └── utils/
│       └── image_utils.py        # Encode/decode helpers
├── tests/
│   └── test_pipeline.py          # Unit tests (no GPU needed)
├── requirements.txt
├── .env.example                  # Configuration reference
└── README.md
```

---

## 🚀 Quick Start

### 1. Create & activate a virtual environment

```bash
cd /Users/anusha/Workspace/NumberPlateDetection
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> **First run note**: On first startup, YOLOv8 will download `yolov8n.pt` (~6 MB) and
> EasyOCR will download its recognition models (~100 MB). Both are cached locally.

### 3. Configure (optional)

```bash
cp .env.example .env
# Edit .env to set YOLO_MODEL_PATH, OCR_LANGUAGES, etc.
```

### 4. Start the server

```bash
uvicorn app.main:app --reload --port 8000
```

Open **http://localhost:8000/docs** for the interactive Swagger UI.

---

## 🛠 API Reference

### `POST /detect`

Upload a vehicle image and receive the detected plate text.

**Request** — multipart form upload:

```bash
curl -X POST http://localhost:8000/detect \
  -F "file=@/path/to/car.jpg" \
  | python3 -m json.tool
```

**Response**:

```json
{
  "plate_text": "MH12AB1234",
  "raw_ocr_text": "MH 12 AB 1234",
  "confidence": 0.91,
  "bounding_box": { "x1": 120, "y1": 340, "x2": 280, "y2": 390 },
  "preprocessing_steps": ["clahe", "denoise", "unsharp_mask"],
  "perspective_corrected": true,
  "detection_confidence": 0.87,
  "matched_regex": true
}
```

### `GET /health`

Liveness probe. Returns `models_loaded: true` once startup is complete.

---

## 🔧 Swapping YOLO Weights (Custom ALPR Model)

The detector is designed to be model-agnostic. To use a custom licence-plate model:

1. Download or train a YOLO model with a `license_plate` class
   (e.g., from [Roboflow Universe](https://universe.roboflow.com/)).
2. Set in your `.env`:
   ```
   YOLO_MODEL_PATH=/path/to/your/model.pt
   YOLO_PLATE_CLASSES=["license_plate"]
   ```
3. Restart the server — no code changes required.

---

## 🧪 Running Tests

```bash
pip install pytest
python -m pytest tests/test_pipeline.py -v
```

Tests use synthetic images (no GPU, no internet, no real photos needed).

---

## ⚙️ Key Configuration Variables

| Variable | Default | Description |
|---|---|---|
| `YOLO_MODEL_PATH` | `yolov8n.pt` | Path to YOLO weights |
| `YOLO_CONF_THRESHOLD` | `0.35` | Min detection confidence |
| `OCR_LANGUAGES` | `["en"]` | EasyOCR language list |
| `OCR_USE_GPU` | `false` | Enable CUDA for OCR |
| `CLAHE_CLIP_LIMIT` | `3.0` | CLAHE aggressiveness (use 3–5 for very dark images) |
| `UNSHARP_STRENGTH` | `1.5` | Sharpening intensity |
| `PERSPECTIVE_SKEW_THRESHOLD_DEG` | `5.0` | Min angle to apply warp |
| `PLATE_REGEX_PATTERN` | Indian format | Regex to validate plate text |

Full reference: [`.env.example`](.env.example)

---

## 🔍 Pipeline Deep-Dive

```
Upload Image
     │
     ▼
┌─────────────────────────────────┐
│ Preprocessor                    │
│  • Grayscale conversion         │
│  • CLAHE (dark image fix)       │  ← Most critical for dark/night images
│  • Non-local means denoise      │
│  • Unsharp masking (blur fix)   │  ← Sharpens text edges
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│ YOLOv8 Detector                 │
│  • Runs on enhanced colour img  │
│  • Returns bounding boxes       │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│ Perspective Corrector           │
│  • Crops plate region           │
│  • Measures skew angle          │
│  • Applies warpPerspective      │  ← Flattens rotated/angled plates
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│ EasyOCR                         │
│  • CRAFT text detection         │
│  • ResNet+LSTM recognition      │  ← Handles blurry, multi-font text
│  • Confidence-filtered output   │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│ Post-Processor                  │
│  • Normalise (uppercase, strip) │
│  • O↔0, I↔1, S↔5 correction    │
│  • Regex pattern validation     │
└─────────────────────────────────┘
                 │
                 ▼
         DetectionResponse JSON
```

---

## 📦 Dependencies Overview

| Package | Purpose |
|---|---|
| `fastapi` + `uvicorn` | Web server |
| `ultralytics` | YOLOv8 detection |
| `easyocr` | Deep-learning OCR |
| `opencv-python-headless` | All CV operations |
| `pydantic-settings` | Configuration management |
| `loguru` | Structured logging |
| `python-multipart` | File upload support |
