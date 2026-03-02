import csv
from pathlib import Path
from ultralytics import YOLO

# Import your custom OCR function
from gps_extractor import extract_gps_from_image

# --- Configuration ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"  # Pointing to the main data directory now
MODEL_PATH = BASE_DIR / "models" / "yolov8_solar_v1.pt"
OUTPUT_CSV = BASE_DIR / "data" / "solar_database.csv"

def build_database():
    print(f"Loading YOLO model from {MODEL_PATH.name}...")
    model = YOLO(MODEL_PATH)
    
    print(f"Scanning {DATA_DIR} for ALL images...")
    # .rglob() recursively searches ALL subfolders!
    image_files = list(DATA_DIR.rglob("*.jpg")) + list(DATA_DIR.rglob("*.png"))
    total_images = len(image_files)
    
    if total_images == 0:
        print(f"Error: No images found inside {DATA_DIR}")
        return

    print(f"Found {total_images} total images. Starting master batch processing...")
    print("This may take a while. Let your RTX 2050 do the heavy lifting...")
    
    # Open the CSV file and set up the writer
    with open(OUTPUT_CSV, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        
        # 1. Write the Database Headers
        writer.writerow(["Filename", "Latitude", "Longitude", "Solar_Panels", "Solar_Boilers"])
        
        # 2. Loop through every single image
        for i, img_path in enumerate(image_files, 1):
            filename = img_path.name
            
            # Run the OCR Sensor
            lat, lon = extract_gps_from_image(str(img_path), show_crop=False)
            
            # Run the YOLO Vision Sensor (verbose=False keeps the terminal clean)
            results = model.predict(source=str(img_path), conf=0.25, verbose=False)
            result = results[0]
            
            # Count the assets
            panels = 0
            boilers = 0
            for box in result.boxes:
                cls_id = int(box.cls[0].item())
                if cls_id == 0:
                    panels += 1
                elif cls_id == 1:
                    boilers += 1
                    
            # 3. Save the fused data row to the CSV
            writer.writerow([filename, lat, lon, panels, boilers])
            
            # Print a progress update every 50 images
            if i % 50 == 0 or i == total_images:
                print(f"Processed {i} / {total_images} images...")

    print(f"\n✅ Master database successfully built and saved to: {OUTPUT_CSV}")

if __name__ == "__main__":
    build_database()