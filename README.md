# Madagascar Solar Asset Distribution Mapper

## Overview
This repository contains an end-to-end computer vision and geospatial mapping pipeline for detecting and localizing solar panels and solar boilers from high-resolution drone and satellite imagery in Madagascar.

The application flow is:

1. Upload one or more images in the Streamlit frontend.
2. Send the batch to the FastAPI `/detect/` endpoint.
3. Extract GPS coordinates from the image stamp using EasyOCR.
4. Run Faster R-CNN inference.
5. Draw detections, count assets, encode annotated images, and return results to the frontend.
6. Log detections and latency metrics into `temp/`.

## Model Summary
- Baseline model: YOLOv8 / CSPDarknet family, `52.7% mAP@50`
- Current inference model: Faster R-CNN / ResNet-50, `74.30% mAP@50`

The FastAPI backend currently serves the Faster R-CNN model from `models/faster_rcnn_resnet50.pth`.

## Repository Structure
```text
LACUNA_SOLAR_PROJECT/
├── api/
│   ├── main.py
│   └── requirements.txt
├── data/
├── demo_images/
├── Dockerfile/
│   ├── backend.Dockerfile
│   └── frontend.Dockerfile
├── frontend/
│   └── app.py
├── models/
├── presentation_assets/
├── reports/
├── runs/
├── src/
├── temp/
├── environment.yml
├── requirements.txt
├── solar_database.csv
└── README.md
```

## Data Setup
The raw dataset is hosted externally and must be downloaded before running the full training pipeline.

1. Download the dataset from the [Lacuna Solar Survey Challenge on Zindi](https://zindi.africa/competitions/lacuna-solar-survey-challenge/data).
2. Extract the archive.
3. Place the images and labels under `data/`.

Minimum expected raw layout:

```text
data/
├── images/
└── yolo_labels/
```

After preprocessing, the project may also create:

```text
data/
├── standardized_images/
└── standardized_labels/
```

## Architecture
**Data Standardization (`src/preprocess_data.py`)**
Raw images are transformed into standardized crops with augmentation using `albumentations`.

**Geospatial OCR (`src/gps_extractor.py`)**
The pipeline crops the telemetry region and uses EasyOCR to extract latitude and longitude from the image stamp.

**Inference API (`api/main.py`)**
The backend loads the Faster R-CNN model, filters predictions, draws detections, counts asset types, encodes annotated images, and logs per-image latency metrics.

**Frontend Dashboard (`frontend/app.py`)**
The Streamlit app provides:
- a macro view based on the root-level `solar_database.csv`
- a micro view that uploads images and calls the FastAPI backend

## Local Setup
These steps are the most reliable way to run the project locally.

### 1. Install dependencies
Use the root requirements file so OCR and shared dependencies are included:

```bash
pip install -r requirements.txt
```

Notes:
- `src/gps_extractor.py` depends on `easyocr`, so the root `requirements.txt` is the safest install path.
- If you prefer Conda, you can use `environment.yml` instead of `pip install -r requirements.txt`.

### 2. Confirm required files
Before starting the app, make sure these files exist:

- `models/faster_rcnn_resnet50.pth`
- `solar_database.csv`

### 3. Start the API backend
From the repository root:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

Main inference route:

```text
POST /detect/
```

### 4. Start the frontend
In a second terminal:

```bash
python -m streamlit run frontend/app.py
```

The frontend defaults to calling:

```text
http://127.0.0.1:8000
```

If you want the frontend to point somewhere else, set:

```bash
API_BASE_URL=http://your-api-host:8000
```

## Docker
Two Dockerfiles are provided under `Dockerfile/`.

### Backend container
Build:

```bash
docker build -f Dockerfile/backend.Dockerfile -t lacuna-api .
```

Run:

```bash
docker run -p 8000:8000 lacuna-api
```

This starts the API on port `8000`.

### Frontend container
Build:

```bash
docker build -f Dockerfile/frontend.Dockerfile -t lacuna-frontend .
```

Run:

```bash
docker run -p 8501:8501 lacuna-frontend
```

This starts Streamlit on port `8501`.

By default, the frontend container uses:

```text
API_BASE_URL=http://host.docker.internal:8000
```

That works well when the backend is running on the host machine with Docker Desktop. If both services should run as containers on the same Docker network, add a compose file or override `API_BASE_URL`.

## Training And Evaluation
If you want to reproduce the training workflow:

Preprocess data:

```bash
python src/preprocess_data.py
```

Train Faster R-CNN:

```bash
python src/train_resnet.py
```

Train YOLO baseline:

```bash
python src/train.py
```

Evaluate Faster R-CNN:

```bash
python src/evaluate_resnet.py
```

If trained weights already exist under `models/`, you can skip training.

## Useful Scripts
- `python src/inference.py` runs a standalone YOLO inference demo on one image.
- `python src/batch_processor.py` builds a large CSV database using YOLO plus OCR.
- `python src/extract_demo_batch.py` copies a curated demo image set into `demo_images/`.
- `python src/generate_presentation_plots.py` generates presentation-ready plots in `presentation_assets/`.
- `python src/visualize_results.py` builds comparison charts for reporting.

## Outputs
- `solar_database.csv` stores the master database used by the frontend macro map.
- `temp/detections_db.csv` stores API detection logs.
- `temp/latency_metrics.csv` stores per-image timing metrics from the API.
- `presentation_assets/slide_latency_plot.png` stores end-to-end latency visualizations.
- `presentation_assets/slide_latency_breakdown_plot.png` stores stage-by-stage latency visualizations.
- `presentation_assets/slide_distribution_plot.png` stores class distribution visuals.

## Notes
- The frontend macro map reads from the root-level `solar_database.csv`.
- The batch analysis workflow sends uploads to the FastAPI backend.
- API latency tracking is end-to-end, not only model forward-pass timing.
- The standalone `src/inference.py` demo still uses YOLO weights from `models/yolov8_solar_v2.pt`.
