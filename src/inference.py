import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import YOLO

# Import the GPS extraction function we built earlier!
from gps_extractor import extract_gps_from_image

# --- Configuration ---
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "runs" / "detect" / "solar_detection_v12" / "weights" / "best.pt"
TEST_IMAGE_PATH = BASE_DIR / "data" / "images" / "ID20ind5kyWq.jpg" 

def run_inference():
    if not MODEL_PATH.exists():
        print(f"Error: Model weights not found at {MODEL_PATH}")
        return
    
    if not TEST_IMAGE_PATH.exists():
        print(f"Error: Test image not found at {TEST_IMAGE_PATH}")
        return

    # 1. EXTRACT LOCALIZATION DATA (OCR)
    print("Extracting GPS coordinates...")
    # Setting show_crop=False so it doesn't interrupt the script with a popup
    lat, lon = extract_gps_from_image(str(TEST_IMAGE_PATH), show_crop=False)

    # 2. RUN OBJECT DETECTION (YOLO)
    print("Loading your trained YOLOv8 model...")
    model = YOLO(MODEL_PATH)
    print(f"Running inference on {TEST_IMAGE_PATH.name}...")
    results = model.predict(source=str(TEST_IMAGE_PATH), conf=0.25) 
    result = results[0]
    
    # 3. COUNT THE ASSETS
    boxes = result.boxes
    panels = 0
    boilers = 0
    for box in boxes:
        cls_id = int(box.cls[0].item())
        if cls_id == 0:
            panels += 1
        elif cls_id == 1:
            boilers += 1
            
    # --- Print the Final Geo-Spatial Record ---
    print("\n" + "=" * 40)
    print("GEO-SPATIAL DETECTION RECORD:")
    print(f"File: {TEST_IMAGE_PATH.name}")
    
    if lat and lon:
        print(f"Location: {lat} Latitude, {lon} Longitude")
    else:
        print("Location: GPS coordinates not found in image stamp.")
        
    print("-" * 40)
    print(f"Solar Panels detected: {panels}")
    print(f"Solar Boilers detected: {boilers}")
    print("=" * 40 + "\n")

    # --- Display the Image ---
    annotated_img = result.plot()
    annotated_img_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(12, 8))
    plt.imshow(annotated_img_rgb)
    plt.axis('off')
    
    # Add the GPS data to the image title if we found it
    title_text = f"Solar Asset Detection"
    if lat and lon:
        title_text += f"\nLocation: {lat}, {lon}"
    plt.title(title_text)
    plt.show()

if __name__ == "__main__":
    run_inference()