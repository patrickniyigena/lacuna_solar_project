# ☀️ Madagascar Solar Asset Distribution Mapper

## Project Overview
This repository contains an end-to-end computer vision and geospatial mapping pipeline designed to detect and localize solar panels and solar boilers from high-resolution drone and satellite imagery in Madagascar. 

The system features a custom Optical Character Recognition (OCR) sensor for GPS extraction, a mathematically robust data augmentation pipeline, and a comparative study between single-stage (YOLOv8) and two-stage (Faster R-CNN ResNet-50) object detectors. The final models are served via a FastAPI backend and visualized on an interactive Streamlit geospatial dashboard.

## 🚀 Key Achievements & Model Performance
As part of our architectural research, we compared two different computer vision models on the exact same augmented dataset. By utilizing image tiling and a heavy ResNet backbone, we achieved a **21.6% absolute increase** in accuracy.

* **Baseline (YOLOv8s / CSPDarknet):** 52.7% mAP@50
* **Final Production Model (Faster R-CNN / ResNet-50):** 74.30% mAP@50

## 📂 Repository Structure

The project is heavily decoupled, separating the model training from the web application infrastructure:

```text
LACUNA_SOLAR_PROJECT/
├── api/
│   └── main.py                 # FastAPI backend (Runs the ResNet-50 model & OCR)
├── data/                       # Local database (Images, labels, generated CSVs)
├── frontend/
│   └── app.py                  # Streamlit UI (Folium Heatmaps & Asset Clustering)
├── models/                     # Saved model weights (.pth and .pt files)
├── reports/
│   └── model_comparison_chart.png  # Matplotlib/Seaborn research visualizations
├── src/                        # Core Machine Learning & Data Engineering Scripts
│   ├── batch_processor.py      # Automates processing thousands of images to build the CSV database
│   ├── evaluate_resnet.py      # Calculates official COCO mAP scores using TorchMetrics
│   ├── gps_extractor.py        # Tesseract OCR pipeline to pull coordinates from raw imagery
│   ├── preprocess_data.py      # Albumentations pipeline (Image tiling, color jitter, padding)
│   ├── train_resnet.py         # PyTorch training loop for Faster R-CNN
│   ├── train.py                # Ultralytics training script for YOLOv8 baseline
│   └── visualize_results.py    # Generates academic comparison charts
├── environment.yml             # Conda environment configuration
├── requirements.txt            # Python dependencies
└── Dockerfile                  # Containerization instructions for AWS deployment
```

## Data Setup & Downloading

The raw dataset for this project is hosted externally and must be downloaded before running the pipeline.

1. Download the official dataset from the [Lacuna Solar Survey Challenge on Zindi](https://zindi.africa/competitions/lacuna-solar-survey-challenge/data).
2. Extract the downloaded archive.
3. Place the images and labels into the `data/` directory so that your local folder structure perfectly matches the following:

```
data/
├── images/ # Contains all raw .jpg or .png drone images
└── yolo_labels/ # Contains all .txt bounding box labels
```

## 🛠️ System Architecture

**Data Standardization (`src/preprocess_data.py`):**  
  Raw drone images are algorithmically cropped into 640x640 tiles to prevent compression loss. Atmospheric noise is simulated using heavy color jitter, flips, and rotations via the `albumentations` library.

- **Geospatial OCR (`src/gps_extractor.py`):**  
  Before an image is processed by the AI, an OpenCV preprocessing filter and Tesseract OCR engine extract the raw flight telemetry (Latitude/Longitude) printed on the image.

- **AI Inference (`api/main.py`):**  
  The image is passed through our Faster R-CNN ResNet-50 model. The system filters out low‑confidence predictions, dynamically draws bounding boxes, and counts the localized assets.

- **Interactive UI (`frontend/app.py`):**  
  A multi‑tab dashboard that calculates localized Megawatt energy capacity, clusters national assets, and generates thermal density heatmaps.

## 💻 How to Use the Project (Local Setup)

To run this project on your local machine, follow these exact steps in order:

### Step 1: Install Dependencies

Ensure you have Python installed, then install the required computer vision and backend libraries:

```bash
pip install -r requirements.txt
```

### Step 2: Preprocess the Data
Once your Zindi data is in the data/ folder, run the standardization script to create the 640x640 augmented dataset:

```bash
python src/preprocess_data.py
```

### Step 3: Start the API Backend
Boot up the PyTorch ResNet-50 inference engine. This will host the AI model on your local port 8000.

```bash
python -m uvicorn api.main:app --reload --reload-dir api
```
### Step 4: Start the Frontend Dashboard
Open a second terminal instance (leave the API running in the first one) and launch the interactive Streamlit user interface:

```bash
python -m streamlit run frontend/app.py
```