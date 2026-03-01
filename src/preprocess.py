import os
import ast
import cv2
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# --- Configuration ---
# __file__ gets the path of THIS script (preprocess.py)
# .resolve().parent gets the 'src' folder
# .parent gets the root 'lacuna_solar_project' folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Now we construct the paths safely from the base directory
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"
CSV_PATH = DATA_DIR / "Train.csv"
YOLO_LABELS_DIR = DATA_DIR / "yolo_labels"

# Create output directory for YOLO text files
YOLO_LABELS_DIR.mkdir(parents=True, exist_ok=True)

def polygon_to_yolo_bbox(polygon_str, img_width, img_height):
    """
    Converts a string representation of a polygon into a normalized YOLO bounding box.
    Includes robust error handling for messy real-world data.
    """
    # Handle empty or null values
    if pd.isna(polygon_str) or polygon_str == '[]':
        return None

    # 1. Safely evaluate the string into a Python list of tuples
    try:
        if isinstance(polygon_str, str):
            polygon = ast.literal_eval(polygon_str)
        else:
            polygon = polygon_str
    except (ValueError, SyntaxError):
        return None

    # Ensure we have a valid list of points
    if not isinstance(polygon, list) or len(polygon) == 0:
        return None

    # 2. Extract X and Y coordinates AND force them to be floats
    # This explicit float() cast is what fixes the TypeError
    try:
        x_coords = [float(point[0]) for point in polygon]
        y_coords = [float(point[1]) for point in polygon]
    except (ValueError, TypeError, IndexError):
        return None # Skip this box if the data is completely corrupted

    # 3. Find the minimum and maximum to create a bounding box
    xmin, xmax = min(x_coords), max(x_coords)
    ymin, ymax = min(y_coords), max(y_coords)

    # 4. Calculate YOLO format values (center x, center y, width, height)
    x_center = (xmin + xmax) / 2.0
    y_center = (ymin + ymax) / 2.0
    box_width = xmax - xmin
    box_height = ymax - ymin

    # 5. Normalize values between 0 and 1 (required by YOLO)
    x_center /= img_width
    y_center /= img_height
    box_width /= img_width
    box_height /= img_height
    
    # Ensure coordinates are tightly bounded between 0 and 1 to prevent YOLO errors
    x_center = max(0.0, min(1.0, x_center))
    y_center = max(0.0, min(1.0, y_center))
    box_width = max(0.0, min(1.0, box_width))
    box_height = max(0.0, min(1.0, box_height))

    return x_center, y_center, box_width, box_height

def process_dataset():
    print(f"Loading dataset from {CSV_PATH}...")
    df = pd.read_csv(CSV_PATH)
    
    # Track missing images to avoid crashing
    missing_images = 0

    print("Generating YOLO label files...")
    # Group by ID because one image might have multiple zones (multiple rows in CSV)
    grouped = df.groupby('ID')

    for img_id, group in tqdm(grouped):
        img_path = IMAGES_DIR / f"{img_id}.jpg"
        
        # We need the image dimensions to normalize the bounding boxes
        img = cv2.imread(str(img_path))
        if img is None:
            missing_images += 1
            continue
            
        img_height, img_width = img.shape[:2]
        
        # Create a .txt file for this image
        label_file_path = YOLO_LABELS_DIR / f"{img_id}.txt"
        
        with open(label_file_path, 'w') as f:
            for _, row in group.iterrows():
                # Assign class: 0 for Panel, 1 for Boiler
                # If a zone has both, we'll create two overlapping boxes for simplicity
                has_panel = row['pan_nbr'] > 0
                has_boiler = row['boil_nbr'] > 0
                
                bbox = polygon_to_yolo_bbox(row['polygon'], img_width, img_height)
                if not bbox:
                    continue
                    
                xc, yc, w, h = bbox
                
                # Write to YOLO format: <class> <x_center> <y_center> <width> <height>
                if has_panel:
                    f.write(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")
                if has_boiler:
                    f.write(f"1 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n")

    print("Finished generating labels!")
    if missing_images > 0:
        print(f"Warning: {missing_images} images from the CSV were not found in the images folder.")

if __name__ == "__main__":
    process_dataset()