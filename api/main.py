import os
import shutil
from pathlib import Path
from fastapi import FastAPI, UploadFile, File
import cv2
import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import numpy as np
import base64

import csv
from typing import List

# Import your custom OCR sensor
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.gps_extractor import extract_gps_from_image

# --- Configuration ---
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "faster_rcnn_resnet50.pth"
TEMP_DIR = BASE_DIR / "temp"
os.makedirs(TEMP_DIR, exist_ok=True)

app = FastAPI(title="Madagascar Solar Asset API (ResNet-50)")

# --- Load the ResNet-50 Engine ---
print("Booting up Faster R-CNN ResNet-50 Engine...")
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

# Rebuild the architecture
model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)
in_features = model.roi_heads.box_predictor.cls_score.in_features
model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 3) # 3 Classes (0: BG, 1: Panel, 2: Boiler)

# Load your 74.3% weights
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=False))
model.to(device)
model.eval() # Set to evaluation mode!

# --- Create the CSV Database ---
DB_PATH = BASE_DIR / "temp" / "detections_db.csv"

# If the CSV doesn't exist yet, create it and write the headers
if not DB_PATH.exists():
    with open(DB_PATH, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "latitude", "longitude", "solar_panels", "solar_boilers"])

@app.post("/detect/")
async def detect_solar_assets_batch(files: List[UploadFile] = File(...)):
    batch_results = []
    
    # Open the CSV in "append" mode to keep a running log
    with open(DB_PATH, mode='a', newline='') as csv_file:
        writer = csv.writer(csv_file)
        
        for file in files:
            temp_file_path = TEMP_DIR / file.filename
            with open(temp_file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)

            try:
                # 1. Extract GPS
                lat, lon = extract_gps_from_image(str(temp_file_path), show_crop=False)

                # 2. Preprocess
                original_img = cv2.imread(str(temp_file_path))
                rgb_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
                img_tensor = torch.as_tensor(rgb_img, dtype=torch.float32).permute(2, 0, 1) / 255.0
                img_tensor = img_tensor.unsqueeze(0).to(device) 

                # 3. Inference
                with torch.no_grad():
                    prediction = model(img_tensor)[0]

                # 4. Draw Boxes & Count
                panels, boilers = 0, 0
                boxes = prediction['boxes'].cpu().numpy()
                scores = prediction['scores'].cpu().numpy()
                labels = prediction['labels'].cpu().numpy()
                CONF_THRESH = 0.50 

                img_h, img_w, _ = original_img.shape
                line_thick = max(4, int(img_w * 0.003)) 
                font_scale = max(0.8, img_w * 0.001)

                for box, score, label in zip(boxes, scores, labels):
                    if score >= CONF_THRESH:
                        x_min, y_min, x_max, y_max = map(int, box)
                        if label == 1:
                            panels += 1
                            color = (0, 255, 0)
                            text = f"Panel: {score:.2f}"
                        elif label == 2:
                            boilers += 1
                            color = (255, 0, 0)
                            text = f"Boiler: {score:.2f}"
                        else:
                            continue

                        cv2.rectangle(original_img, (x_min, y_min), (x_max, y_max), color, line_thick)
                        text_thickness = max(2, line_thick // 2)
                        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness)
                        cv2.rectangle(original_img, (x_min, y_min - th - 15), (x_min + tw + 5, y_min), color, -1)
                        cv2.putText(original_img, text, (x_min + 2, y_min - 5), 
                                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), text_thickness)

                # 5. Save to our CSV "Database"
                writer.writerow([file.filename, lat, lon, panels, boilers])

                # 6. Encode for Streamlit
                _, buffer = cv2.imencode('.jpg', original_img)
                img_base64 = base64.b64encode(buffer).decode('utf-8')

                batch_results.append({
                    "filename": file.filename,
                    "location": {"latitude": lat, "longitude": lon},
                    "detections": {"solar_panels": panels, "solar_boilers": boilers},
                    "image_base64": img_base64
                })

            finally:
                if temp_file_path.exists():
                    temp_file_path.unlink()
                    
    return {"results": batch_results}

if __name__ == "__main__":
    import uvicorn
    print("Starting FastAPI server...")
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)