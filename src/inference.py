import cv2
import matplotlib.pyplot as plt
from pathlib import Path
import torch
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from gps_extractor import extract_gps_from_image

# --- Configuration ---
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "faster_rcnn_resnet50.pth"
TEST_IMAGE_PATH = BASE_DIR / "data" / "images" / "ID20ind5kyWq.jpg" 
CONF_THRESH = 0.50


def load_model(device):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 3)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=False))
    model.to(device)
    model.eval()
    return model

def run_inference():
    if not MODEL_PATH.exists():
        print(f"Error: Model weights not found at {MODEL_PATH}")
        return
    
    if not TEST_IMAGE_PATH.exists():
        print(f"Error: Test image not found at {TEST_IMAGE_PATH}")
        return

    # 1. EXTRACT LOCALIZATION DATA (OCR)
    print("Extracting GPS coordinates...")
    lat, lon = extract_gps_from_image(str(TEST_IMAGE_PATH), show_crop=False)

    # 2. RUN OBJECT DETECTION (FASTER R-CNN)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Loading Faster R-CNN model on {device}...")
    model = load_model(device)
    print(f"Running inference on {TEST_IMAGE_PATH.name}...")
    original_img = cv2.imread(str(TEST_IMAGE_PATH))
    if original_img is None:
        print(f"Error: Could not load image at {TEST_IMAGE_PATH}")
        return

    rgb_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    img_tensor = torch.as_tensor(rgb_img, dtype=torch.float32).permute(2, 0, 1) / 255.0
    img_tensor = img_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        prediction = model(img_tensor)[0]
    
    # 3. COUNT THE ASSETS
    panels = 0
    boilers = 0

    boxes = prediction["boxes"].cpu().numpy()
    scores = prediction["scores"].cpu().numpy()
    labels = prediction["labels"].cpu().numpy()

    annotated_img = original_img.copy()
    for box, score, label in zip(boxes, scores, labels):
        if score < CONF_THRESH:
            continue

        x1, y1, x2, y2 = box.astype(int)
        if label == 1:
            panels += 1
            class_name = "Solar Panel"
            color = (0, 200, 0)
        elif label == 2:
            boilers += 1
            class_name = "Solar Boiler"
            color = (255, 140, 0)
        else:
            continue

        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
        caption = f"{class_name}: {score:.2f}"
        cv2.putText(
            annotated_img,
            caption,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
            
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
