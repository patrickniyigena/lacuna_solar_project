import os
import shutil
import random
from pathlib import Path
from tqdm import tqdm

# --- Configuration ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Source folders (where your data is right now)
SRC_IMAGES_DIR = DATA_DIR / "images"
SRC_LABELS_DIR = DATA_DIR / "yolo_labels"

# Destination folders (where YOLO wants the data)
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"

# Define the 80/20 split ratio
SPLIT_RATIO = 0.8 

def setup_directories():
    """Creates the necessary subdirectories for images and labels."""
    for split_dir in [TRAIN_DIR, VAL_DIR]:
        (split_dir / "images").mkdir(parents=True, exist_ok=True)
        (split_dir / "labels").mkdir(parents=True, exist_ok=True)

def split_dataset():
    print("Fetching label files...")
    # Get all the .txt files we successfully generated
    all_labels = list(SRC_LABELS_DIR.glob("*.txt"))
    
    # Shuffle the data to ensure a random distribution of panels/boilers
    random.seed(42)
    random.shuffle(all_labels)

    # Calculate the split index
    split_idx = int(len(all_labels) * SPLIT_RATIO)
    train_labels = all_labels[:split_idx]
    val_labels = all_labels[split_idx:]

    print(f"Total valid images: {len(all_labels)}")
    print(f"Allocating {len(train_labels)} to Training and {len(val_labels)} to Validation...")

    def copy_files(label_paths, dest_dir, split_name):
        for label_path in tqdm(label_paths, desc=f"Copying {split_name} data"):
            # The image has the exact same name as the label, just a .jpg extension
            img_name = label_path.stem + ".jpg"
            img_path = SRC_IMAGES_DIR / img_name

            if img_path.exists():
                # Copy image and label to their new homes
                shutil.copy(img_path, dest_dir / "images" / img_name)
                shutil.copy(label_path, dest_dir / "labels" / label_path.name)
            else:
                print(f"Warning: Could not find image {img_name}")

    copy_files(train_labels, TRAIN_DIR, "Train")
    copy_files(val_labels, VAL_DIR, "Val")
    
    print("Dataset successfully split into YOLO format!")

if __name__ == "__main__":
    setup_directories()
    split_dataset()