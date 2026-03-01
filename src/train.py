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
    Initializes and trains the YOLOv8 model.
    """
    print("Loading YOLOv8 Nano model...")
    # This will automatically download the pre-trained weights the first time
    model = YOLO('yolov8n.pt') 
    
    print("Starting training on GPU...")
    # The train function handles the training loop automatically
    results = model.train(
        data=str(YAML_PATH),
        epochs=20,          # Starting with 20 epochs for a rapid prototype
        imgsz=640,          # Resize images to 640x640 during training
        batch=8,            # A batch size of 8 prevents running out of memory on a 4GB GPU
        device='0',         # Forces the use of your NVIDIA GPU
        project='runs',     # Saves results to a 'runs/' folder in your root directory
        name='solar_detection_v1'
    )
    
    print("Training complete! Check the 'runs/' folder for metrics and weight files.")

if __name__ == '__main__':
    create_yaml_config()
    train_model()