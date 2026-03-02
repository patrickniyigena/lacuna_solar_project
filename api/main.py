import os
import sys
import shutil
from pathlib import Path
from fastapi import FastAPI, UploadFile, File
from ultralytics import YOLO
import cv2        # <--- NEW: For image processing
import base64     # <--- NEW: For encoding the image for the web

# --- Configuration & Path Setup ---
BASE_DIR = Path(__file__).resolve().parent.parent

# Add the src/ folder to Python's path so we can import your OCR script
sys.path.append(str(BASE_DIR / "src"))
from gps_extractor import extract_gps_from_image

# Initialize the FastAPI app
app = FastAPI(
    title="Madagascar Solar Asset Detection API",
    description="Analyzes drone/satellite imagery to count solar panels and extract GPS coordinates.",
    version="1.0"
)

# Load the YOLO model once when the server starts
# Make sure you copied your best.pt file into a 'models' folder like we discussed earlier!
MODEL_PATH = BASE_DIR / "models" / "yolov8_solar_v1.pt"
print(f"Loading YOLO model from {MODEL_PATH}...")
model = YOLO(MODEL_PATH)

# Ensure a temporary directory exists for incoming uploads
TEMP_DIR = BASE_DIR / "data" / "temp"
TEMP_DIR.mkdir(parents=True, exist_ok=True)

@app.get("/")
def health_check():
    """Simple health check endpoint to verify the server is running."""
    return {"status": "Active", "model_loaded": MODEL_PATH.name}

@app.post("/detect/")
async def detect_solar_assets(file: UploadFile = File(...)):
    temp_file_path = TEMP_DIR / file.filename
    with open(temp_file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        # 1. Extract GPS
        lat, lon = extract_gps_from_image(str(temp_file_path), show_crop=False)

        # 2. Run YOLO
        results = model.predict(source=str(temp_file_path), conf=0.25, verbose=False)
        result = results[0]

        # 3. Count Assets
        panels, boilers = 0, 0
        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            if cls_id == 0:
                panels += 1
            elif cls_id == 1:
                boilers += 1

        # 4. Generate the Bounding Box Image!
        annotated_img = result.plot()  # YOLO draws the boxes here
        _, buffer = cv2.imencode('.jpg', annotated_img) # Compress to JPG
        img_base64 = base64.b64encode(buffer).decode('utf-8') # Convert to text string

        # 5. Return everything
        response_data = {
            "filename": file.filename,
            "location": {"latitude": lat, "longitude": lon},
            "detections": {"solar_panels": panels, "solar_boilers": boilers},
            "image_base64": img_base64  # <--- NEW: The image is now in the JSON
        }
        
        return response_data

    finally:
        if temp_file_path.exists():
            temp_file_path.unlink()

if __name__ == "__main__":
    import uvicorn
    print("Starting FastAPI server...")
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)