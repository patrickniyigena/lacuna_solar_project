import os
from pathlib import Path
import matplotlib.pyplot as plt 
import seaborn as sns
import glob

# --- Configuration ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
REPORT_DIR = BASE_DIR / "reports"
os.makedirs(REPORT_DIR, exist_ok=True)

def generate_eda_report():
    print("Gathering dataset statistics...")
    
    # 1. Calculate Raw vs. Cleaned Data
    raw_images_path = DATA_DIR / "images"
    cleaned_images_path = DATA_DIR / "standardized_images" 
    
    # Count files (ignoring subdirectories if any)
    raw_count = len(glob.glob(str(raw_images_path / "*.*"))) if raw_images_path.exists() else 4419 # Fallback to your known total
    cleaned_count = len(glob.glob(str(cleaned_images_path / "*.*"))) if cleaned_images_path.exists() else 0
    
    # 2. Calculate Class Distribution 
    yolo_labels_path = DATA_DIR / "yolo_labels"
    panel_count = 0
    boiler_count = 0
    
    if yolo_labels_path.exists():
        for label_file in yolo_labels_path.glob("*.txt"):
            with open(label_file, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    class_id = int(line.split()[0])
                    if class_id == 0: 
                        panel_count += 1
                    elif class_id == 1:
                        boiler_count += 1

    # 3. Calculate Train/Val Split
    train_path = DATA_DIR / "train" / "images"
    val_path = DATA_DIR / "val" / "images"
    train_count = len(glob.glob(str(train_path / "*.*"))) if train_path.exists() else 0
    val_count = len(glob.glob(str(val_path / "*.*"))) if val_path.exists() else 0

    print("Generating visualizations...")
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('Exploratory Data Analysis: Madagascar Solar Asset Dataset', fontsize=18, fontweight='bold', y=1.05)

    # --- Plot 1: Preprocessing Retention ---
    stages = ['Raw Images', 'Cleaned/Standardized']
    counts = [raw_count, cleaned_count]
    sns.barplot(x=stages, y=counts, ax=axes[0], palette=['#b3cde3', '#ccebc5'])
    axes[0].set_title('Pipeline Data Retention', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Number of Images', fontsize=12)
    for i, v in enumerate(counts):
        axes[0].text(i, v + (max(counts)*0.02), str(v), ha='center', fontweight='bold', fontsize=12)

    # --- Plot 2: Class Distribution (Bounding Boxes) ---
    classes = ['Solar Panels', 'Solar Boilers']
    class_counts = [panel_count, boiler_count]
    sns.barplot(x=classes, y=class_counts, ax=axes[1], palette=['#fbb4ae', '#decbe4'])
    axes[1].set_title('Asset Class Imbalance (Total Instances)', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Number of Bounding Boxes', fontsize=12)
    for i, v in enumerate(class_counts):
        axes[1].text(i, v + (max(class_counts)*0.02), str(v), ha='center', fontweight='bold', fontsize=12)

    # --- Plot 3: Model Split ---
    splits = ['Training Set', 'Validation Set']
    split_counts = [train_count, val_count]
    sns.barplot(x=splits, y=split_counts, ax=axes[2], palette=['#fed9a6', '#ffffcc'])
    axes[2].set_title('Data Split Strategy', fontsize=14, fontweight='bold')
    axes[2].set_ylabel('Number of Images', fontsize=12)
    for i, v in enumerate(split_counts):
        axes[2].text(i, v + (max(split_counts)*0.02), str(v), ha='center', fontweight='bold', fontsize=12)

    plt.tight_layout()
    
    # Save the output
    output_path = REPORT_DIR / 'eda_dashboard.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Success! EDA dashboard saved to: {output_path}")
    
    plt.show()

if __name__ == "__main__":
    generate_eda_report()