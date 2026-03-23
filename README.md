# ☀️ Madagascar Solar Asset Distribution Mapper

## Project Overview
This repository contains an end-to-end computer vision and geospatial mapping pipeline designed to detect and localize solar panels and solar boilers from high-resolution drone and satellite imagery in Madagascar.

The system combines OCR-based GPS extraction, data preprocessing and augmentation, a comparative study between single-stage (YOLOv8) and two-stage (Faster R-CNN ResNet-50) object detectors, a FastAPI inference backend, and a Streamlit geospatial dashboard for visualization.

The current application path used by the dashboard is:

1. Upload one or more images in the Streamlit frontend.
2. Send the batch to the FastAPI `/detect/` endpoint.
3. Extract GPS coordinates from the image stamp using EasyOCR.
4. Run Faster R-CNN inference.
5. Draw detections, count assets, encode annotated images, and return results to the frontend.
6. Log batch detections and per-image latency metrics into `temp/`.

## 🚀 Key Achievements & Model Performance
As part of the modeling study in this repository, two detector families were compared on the same solar asset dataset.

* **Baseline (YOLOv8 / CSPDarknet family):** 52.7% mAP@50
* **Final Production Model (Faster R-CNN / ResNet-50):** 74.30% mAP@50

This Faster R-CNN model is the one currently loaded by the FastAPI backend and displayed in the Streamlit batch analysis workflow.

## 📂 Repository Structure

The project is split across model training, backend inference, dashboard visualization, and presentation/reporting utilities:

```text
LACUNA_SOLAR_PROJECT/
├── api/
│   ├── main.py                      # FastAPI backend serving Faster R-CNN batch inference
│   └── requirements.txt             # API-specific dependencies
├── data/                            # Images, labels, processed datasets, and intermediate data
├── demo_images/                     # Curated demo batch extracted from the main CSV database
├── frontend/
│   ├── app.py                       # Streamlit dashboard with macro/micro geospatial views
│   ├── requirements.txt             # Frontend-specific dependencies
│   └── solar_database.csv           # Optional copied CSV snapshot for dashboard/demo use
├── models/                          # Saved model weights (.pth and .pt files)
├── presentation_assets/             # Generated slide-ready figures and plot recommendations
├── reports/                         # Research visualizations and report assets
├── runs/                            # Training outputs from Ultralytics experiments
├── src/                             # Core ML, preprocessing, and utility scripts
│   ├── batch_processor.py           # Bulk YOLO-based processing to build a solar asset CSV
│   ├── eda_visualizations.py        # Exploratory plots for the dataset
│   ├── evaluate_resnet.py           # Faster R-CNN evaluation using TorchMetrics
│   ├── extract_demo_batch.py        # Copies a clean 30-image demo batch from the master CSV
│   ├── extract_gps_images.py        # Utilities for GPS/image extraction workflows
│   ├── generate_presentation_plots.py # Builds slide-ready latency and distribution plots
│   ├── gps_extractor.py             # OCR-based GPS extraction from image telemetry stamps
│   ├── inference.py                 # Standalone YOLO inference demo on a single image
│   ├── preprocess.py                # YOLO label generation / preprocessing utilities
│   ├── preprocess_data.py           # Augmentation and standardization pipeline
│   ├── split_data.py                # Dataset split utility for YOLO workflows
│   ├── train.py                     # Ultralytics YOLO training script
│   ├── train_resnet.py              # PyTorch Faster R-CNN training loop
│   └── visualize_results.py         # Model comparison chart generation
├── temp/                            # Temporary files, detection logs, and latency metrics
├── Dockerfile                       # Containerization instructions
├── environment.yml                  # Conda environment configuration
├── requirements.txt                 # Project-level Python dependencies
└── README.md
```

## Data Setup & Downloading

The raw dataset for this project is hosted externally and must be downloaded before running the full pipeline.

1. Download the dataset from the [Lacuna Solar Survey Challenge on Zindi](https://zindi.africa/competitions/lacuna-solar-survey-challenge/data).
2. Extract the downloaded archive.
3. Place the images and labels into the `data/` directory so the repository can find the raw inputs.

Minimum expected raw layout:

```text
data/
├── images/        # Raw .jpg or .png imagery
└── yolo_labels/   # YOLO-format .txt bounding box labels
```

After preprocessing, the project may also create:

```text
data/
├── standardized_images/
└── standardized_labels/
```

## 🛠️ System Architecture

**Data Standardization (`src/preprocess_data.py`):**  
Raw images are transformed into standardized 640x640 crops with augmentation using `albumentations`, including random crop, flip, rotation, and color jitter.

**Geospatial OCR (`src/gps_extractor.py`):**  
Before detection, the pipeline crops the image telemetry region and uses EasyOCR to extract latitude and longitude from the overlaid image stamp.

**AI Inference (`api/main.py`):**  
The image is passed through the Faster R-CNN ResNet-50 model. The backend filters low-confidence predictions, draws bounding boxes, counts asset types, encodes annotated images for the frontend, and logs per-image latency breakdowns.

**Interactive UI (`frontend/app.py`):**  
The Streamlit dashboard provides a national geospatial view from `data/solar_database.csv` and a batch-analysis tab that sends uploaded images to the FastAPI backend for live detection.

## 📈 Outputs and Generated Assets

The repository currently produces several useful outputs depending on which scripts you run:

* `data/solar_database.csv` for the master database generated by `src/batch_processor.py`.
* `temp/detections_db.csv` for API detection logs.
* `temp/latency_metrics.csv` for per-image timing breakdowns from the FastAPI inference pipeline.
* `presentation_assets/slide_latency_plot.png` for end-to-end latency distribution.
* `presentation_assets/slide_latency_breakdown_plot.png` for stage-by-stage latency breakdown.
* `presentation_assets/slide_distribution_plot.png` for class imbalance storytelling.
* `presentation_assets/plot_recommendations.txt` for additional computer vision plots suitable for presentations.

## 💻 How to Use the Project (Local Setup)

To run the main application locally, follow these steps:

### Step 1: Install Dependencies

Ensure Python is installed, then install the required dependencies:

```bash
pip install -r requirements.txt
```

If you prefer to separate environments, you can also install the frontend or API requirements from their respective subfolders.

### Step 2: Prepare the Data

Once the dataset is available under `data/`, run the preprocessing pipeline to generate the standardized training set:

```bash
python src/preprocess_data.py
```

### Step 3: Train or Reuse a Model

Train Faster R-CNN:

```bash
python src/train_resnet.py
```

Train YOLO baseline:

```bash
python src/train.py
```

If trained weights already exist under `models/`, you can skip this step.

### Step 4: Evaluate the Faster R-CNN Model

```bash
python src/evaluate_resnet.py
```

### Step 5: Start the API Backend

Boot the Faster R-CNN inference engine locally:

```bash
python -m uvicorn api.main:app --reload --reload-dir api
```

The main batch inference route is:

```text
POST /detect/
```

### Step 6: Start the Frontend Dashboard

Open a second terminal and launch the Streamlit app:

```bash
python -m streamlit run frontend/app.py
```

## 🔬 Useful Standalone Scripts

Some scripts are especially useful for demos, analysis, and reporting:

* `python src/inference.py` runs a standalone YOLO inference demo on one image.
* `python src/batch_processor.py` builds a large CSV database using YOLO plus OCR.
* `python src/extract_demo_batch.py` copies a curated demo image set into `demo_images/`.
* `python src/generate_presentation_plots.py` generates the presentation-ready plots in `presentation_assets/`.
* `python src/visualize_results.py` builds comparison charts for model reporting.

## Notes on the Current State

* The FastAPI backend currently serves the Faster R-CNN model from `models/faster_rcnn_resnet50.pth`.
* The standalone `src/inference.py` demo still uses YOLO weights from `models/yolov8_solar_v2.pt`.
* The frontend’s national map reads from `data/solar_database.csv`.
* API latency is now tracked as end-to-end pipeline timing, not only model forward-pass timing.

## Future Improvements

The repository already contains the building blocks for additional evaluation and presentation work. Good next additions include:

* Precision-recall curves per class.
* Confusion matrices for detector error analysis.
* Confidence score distributions by class.
* Latency vs. detection-count analysis.
* Qualitative galleries of true positives, false positives, and missed detections.
