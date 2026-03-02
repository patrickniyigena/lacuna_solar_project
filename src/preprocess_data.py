import os
import cv2
import albumentations as A
from pathlib import Path
from tqdm import tqdm  

# --- Configuration ---
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_IMAGE_DIR = BASE_DIR / "data" / "images"
RAW_LABEL_DIR = BASE_DIR / "data" / "yolo_labels"

OUTPUT_IMAGE_DIR = BASE_DIR / "data" / "standardized_images"
OUTPUT_LABEL_DIR = BASE_DIR / "data" / "standardized_labels"

os.makedirs(OUTPUT_IMAGE_DIR, exist_ok=True)
os.makedirs(OUTPUT_LABEL_DIR, exist_ok=True)

# --- The Augmentation Pipeline ---
transform = A.Compose([
    A.RandomCrop(width=640, height=640),          
    A.HorizontalFlip(p=0.5),                      
    A.RandomRotate90(p=0.5),                      
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.7)
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'], min_visibility=0.3))

def load_yolo_labels(label_path):
    bboxes = []
    class_labels = []
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for line in f.readlines():
                parts = line.strip().split()
                if len(parts) == 5:
                    class_labels.append(int(parts[0]))
                    bboxes.append([float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])])
    return bboxes, class_labels

def save_yolo_labels(bboxes, class_labels, output_path):
    with open(output_path, 'w') as f:
        for bbox, cls in zip(bboxes, class_labels):
            f.write(f"{cls} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n")

def process_dataset():
    images = list(RAW_IMAGE_DIR.rglob("*.jpg")) + list(RAW_IMAGE_DIR.rglob("*.png"))
    total = len(images)
    print(f"Starting standardization of {total} images...")
    
    success_count = 0
    missing_labels = 0
    math_errors = 0
    
    
    for img_path in tqdm(images, desc="Processing Images", unit="img"):
        
        # SMART PATHING
        label_path_str = str(img_path).replace('images', 'yolo_labels').rsplit('.', 1)[0] + '.txt'
        label_path = Path(label_path_str)
        
        if not label_path.exists():
            missing_labels += 1
            continue

        image = cv2.imread(str(img_path))
        if image is None:
            continue
            
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        bboxes, class_labels = load_yolo_labels(label_path)
        
        if not bboxes:
            missing_labels += 1
            continue

        try:
            transformed = transform(image=image, bboxes=bboxes, class_labels=class_labels)
            
            output_img_path = OUTPUT_IMAGE_DIR / f"aug_{img_path.name}"
            cv2.imwrite(str(output_img_path), cv2.cvtColor(transformed['image'], cv2.COLOR_RGB2BGR))
            
            output_lbl_path = OUTPUT_LABEL_DIR / f"aug_{img_path.stem}.txt"
            save_yolo_labels(transformed['bboxes'], transformed['class_labels'], output_lbl_path)
            
            success_count += 1
            
        except Exception as e:
            if math_errors == 0: 
                # Use tqdm.write instead of print to protect the progress bar UI
                tqdm.write(f"\n[DEBUG] Augmentation Error on {img_path.name}: {e}")
            math_errors += 1

    print(f"\n✅ Pipeline complete!")
    print(f"-> Successfully Generated: {success_count}")
    print(f"-> Skipped (Missing/Empty Labels): {missing_labels}")
    print(f"-> Skipped (Bounding Box Math Errors): {math_errors}")

if __name__ == "__main__":
    process_dataset()