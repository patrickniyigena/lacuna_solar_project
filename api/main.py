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
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
model.to(device)
model.eval() # Set to evaluation mode!

@app.post("/detect/")
async def detect_solar_assets(file: UploadFile = File(...)):
    temp_file_path = TEMP_DIR / file.filename
    with open(temp_file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        # 1. Extract GPS (Your OCR Sensor)
        lat, lon = extract_gps_from_image(str(temp_file_path), show_crop=False)

        # 2. Preprocess Image for PyTorch
        original_img = cv2.imread(str(temp_file_path))
        rgb_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
        
        # Convert to tensor and normalize (0 to 1)
        img_tensor = torch.as_tensor(rgb_img, dtype=torch.float32).permute(2, 0, 1) / 255.0
        img_tensor = img_tensor.unsqueeze(0).to(device) # Add batch dimension

        # 3. Run AI Inference
        with torch.no_grad():
            prediction = model(img_tensor)[0]

        # 4. Parse Results & Draw Bounding Boxes
        panels, boilers = 0, 0
        boxes = prediction['boxes'].cpu().numpy()
        scores = prediction['scores'].cpu().numpy()
        labels = prediction['labels'].cpu().numpy()
        
        CONF_THRESH = 0.50 

        # --- NEW: Dynamic Scaling ---
        # Calculate thickness and font size based on the massive drone image dimensions
        img_h, img_w, _ = original_img.shape
        line_thick = max(4, int(img_w * 0.003)) 
        font_scale = max(0.8, img_w * 0.001)

        for box, score, label in zip(boxes, scores, labels):
            if score >= CONF_THRESH:
                x_min, y_min, x_max, y_max = map(int, box)
                
                if label == 1:
                    panels += 1
                    color = (0, 255, 0) # Green
                    text = f"Panel: {score:.2f}"
                elif label == 2:
                    boilers += 1
                    color = (255, 0, 0) # Blue
                    text = f"Boiler: {score:.2f}"
                else:
                    continue

                # 1. Draw the thick bounding box
                cv2.rectangle(original_img, (x_min, y_min), (x_max, y_max), color, line_thick)
                
                # 2. Calculate text size to draw a solid background rectangle
                text_thickness = max(2, line_thick // 2)
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness)
                cv2.rectangle(original_img, (x_min, y_min - th - 15), (x_min + tw + 5, y_min), color, -1)
                
                # 3. Draw white text over the solid colored background
                cv2.putText(original_img, text, (x_min + 2, y_min - 5), 
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), text_thickness)

        # 5. Encode the annotated image for the Streamlit web dashboard
        _, buffer = cv2.imencode('.jpg', original_img)
        img_base64 = base64.b64encode(buffer).decode('utf-8')

        # 6. Return standard JSON payload
        response_data = {
            "filename": file.filename,
            "location": {"latitude": lat, "longitude": lon},
            "detections": {"solar_panels": panels, "solar_boilers": boilers},
            "image_base64": img_base64
        }
        
        return response_data

    finally:
        # Clean up the hard drive
        if temp_file_path.exists():
            temp_file_path.unlink()

if __name__ == "__main__":
    import uvicorn
    print("Starting FastAPI server...")
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)