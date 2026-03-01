import os
import yaml
from pathlib import Path
from ultralytics import YOLO

# --- Configuration ---
# Paths are relative to where you run the script (the root project folder)
DATA_DIR = Path("data")
YAML_PATH = DATA_DIR / "solar_dataset.yaml"

def create_yaml_config():
    """
    YOLO needs a config file to know where the data is and what the classes are.
    We generate it dynamically here.
    """
    # Note: For a quick test, we are pointing both train and val to the same folder.
    # We will need to split these properly for actual model evaluation.
    data_config = {
        'path': str(DATA_DIR.absolute()),  # Absolute path to the data folder
        'train': 'train/images',           # <--- UPDATED: Point to new train folder
        'val': 'val/images',               # <--- UPDATED: Point to new val folder
        'names': {
            0: 'solar_panel',
            1: 'solar_boiler'
        }
    }
    
    with open(YAML_PATH, 'w') as f:
        yaml.dump(data_config, f, default_flow_style=False)
    
    print(f"Created YOLO configuration file at {YAML_PATH}")

def train_model():
    """
    Initializes and trains the YOLOv8 model for maximum mAP.
    """
    print("Loading YOLOv8 Small model (higher capacity)...")
    # Upgrading from Nano (n) to Small (s) for better feature extraction
    model = YOLO('yolov8s.pt') 
    
    print("Starting extended training run on GPU...")
    results = model.train(
        data=str(YAML_PATH),
        epochs=100,         # Give the model enough time to learn
        patience=20,        # Stop early if mAP doesn't improve for 20 epochs
        imgsz=640,          # Standard resolution
        batch=8,            # If your RTX 2050 throws an "Out of Memory" error, change this to 4
        device='0',         
        project='runs',     
        name='solar_detection_v2_small', # New folder name so we don't mix up versions
        # These parameters help combat your class imbalance (1345 panels vs 166 boilers)
        cls=1.0,            # Weight the classification loss higher
        box=7.5             # Weight the bounding box accuracy higher
    )
    
    print("Training complete! Check the runs/solar_detection_v2_small/ folder.")

if __name__ == '__main__':
    create_yaml_config()
    train_model()