import os
import yaml
from pathlib import Path
from ultralytics import YOLO

# --- Configuration ---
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
        'path': str(DATA_DIR.absolute()),  
        'train': 'train/images',           
        'val': 'val/images',               
        'names': {
            0: 'solar_panel',
            1: 'solar_boiler'
        }
    }
    
    with open(YAML_PATH, 'w') as f:
        yaml.dump(data_config, f, default_flow_style=False)
    
    print(f"Created YOLO configuration file at {YAML_PATH}")

def train_model():
    # Load your previously trained weights to continue learning, 
    # OR load 'yolov8n.pt' to start fresh at the new resolution
    model = YOLO("yolov8n.pt") 

    # --- THE HIGH-RESOLUTION RUN ---
    results = model.train(
        data="data/solar_dataset.yaml",  # <-- THE FIX: Added 'solar_' to the filename
        epochs=50,             
        imgsz=1024,            
        batch=4,               
        name="yolov8_solar_1024", 
        device=0               
    )
    
    print("Training complete! Check the 'runs/' folder for metrics and weight files.")

if __name__ == '__main__':
    create_yaml_config()
    train_model()