import csv
from pathlib import Path
import cv2
import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from gps_extractor import extract_gps_from_image


# --- Configuration ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data/images"  
MODEL_PATH = BASE_DIR / "models" / "faster_rcnn_resnet50.pth"
OUTPUT_CSV = BASE_DIR / "data" / "solar_database.csv"
CONF_THRESH = 0.50

def build_database():
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"Loading Faster R-CNN model from {MODEL_PATH.name} on {device}...")

    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 3)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=False))
    model.to(device)
    model.eval()
    
    print(f"Scanning {DATA_DIR} for ALL images...")
    # .rglob() recursively searches ALL subfolders!
    image_files = list(DATA_DIR.rglob("*.jpg")) + list(DATA_DIR.rglob("*.png"))
    total_images = len(image_files)
    
    if total_images == 0:
        print(f"Error: No images found inside {DATA_DIR}")
        return

    print(f"Found {total_images} total images. Starting master batch processing...")
    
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
            
            # Run the Faster R-CNN vision model
            original_img = cv2.imread(str(img_path))
            if original_img is None:
                print(f"Warning: Could not load image {img_path}")
                continue

            rgb_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
            img_tensor = torch.as_tensor(rgb_img, dtype=torch.float32).permute(2, 0, 1) / 255.0
            img_tensor = img_tensor.unsqueeze(0).to(device)

            with torch.no_grad():
                prediction = model(img_tensor)[0]
            
            # Count the assets
            panels = 0
            boilers = 0

            boxes = prediction["boxes"].cpu().numpy()
            scores = prediction["scores"].cpu().numpy()
            labels = prediction["labels"].cpu().numpy()

            for _, score, label in zip(boxes, scores, labels):
                if score < CONF_THRESH:
                    continue

                if label == 1:
                    panels += 1
                elif label == 2:
                    boilers += 1
                    
            # 3. Save the fused data row to the CSV
            writer.writerow([filename, lat, lon, panels, boilers])
            
            # Print a progress update every 50 images
            if i % 50 == 0 or i == total_images:
                print(f"Processed {i} / {total_images} images...")

    print(f"\n Master database successfully built and saved to: {OUTPUT_CSV}")

if __name__ == "__main__":
    build_database()
