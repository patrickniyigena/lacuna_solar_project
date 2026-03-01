import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import YOLO

# --- Configuration ---
BASE_DIR = Path(__file__).resolve().parent.parent

# YOLO saves the best weights in this specific directory structure
MODEL_PATH = BASE_DIR / "models" / "yolov8_solar_v1.pt"

# Let's test it on one of the drone images you uploaded earlier
# Make sure this file actually exists in your images folder!
TEST_IMAGE_PATH = BASE_DIR / "data" / "images" / "ID20ind5kyWq.jpg" 

def run_inference():
    if not MODEL_PATH.exists():
        print(f"Error: Model weights not found at {MODEL_PATH}")
        print("Wait for the training script to finish 100% before running this!")
        return
    
    if not TEST_IMAGE_PATH.exists():
        print(f"Error: Test image not found at {TEST_IMAGE_PATH}")
        return

    print("Loading your trained YOLOv8 model...")
    model = YOLO(MODEL_PATH)

    print(f"Running inference on {TEST_IMAGE_PATH.name}...")
    
    # Run the prediction. 
    # conf=0.25 tells the model to ignore any predictions it is less than 25% confident about.
    results = model.predict(source=str(TEST_IMAGE_PATH), conf=0.25) 
    
    # YOLO returns a list of results (one for each image). We only passed one image.
    result = results[0]
    
    # YOLO has a built-in function to draw the bounding boxes and labels onto the image array
    annotated_img = result.plot()
    
    # OpenCV loads images in BGR color space, but Matplotlib displays in RGB.
    # We have to convert it so the colors don't look weird.
    annotated_img_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)

    # --- Display the Image ---
    plt.figure(figsize=(12, 8))
    plt.imshow(annotated_img_rgb)
    plt.axis('off')
    plt.title("Solar Asset Detection Results")
    plt.show()

    # --- Print the Counting Metrics ---
    # Your proposal requires counting the assets, so let's extract the raw numbers
    boxes = result.boxes
    panels = 0
    boilers = 0
    
    for box in boxes:
        # Get the class ID (0 for panel, 1 for boiler)
        cls_id = int(box.cls[0].item())
        if cls_id == 0:
            panels += 1
        elif cls_id == 1:
            boilers += 1
            
    print("-" * 30)
    print("DETECTION SUMMARY:")
    print(f"Solar Panels found: {panels}")
    print(f"Solar Boilers found: {boilers}")
    print("-" * 30)

if __name__ == "__main__":
    run_inference()