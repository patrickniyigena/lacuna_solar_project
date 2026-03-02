import torch
import torchvision
from torch.utils.data import DataLoader
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchmetrics.detection.mean_ap import MeanAveragePrecision
from pathlib import Path

# Import the Dataset and Collate function you already wrote!
from train_resnet import SolarDataset, collate_fn

# --- Configuration ---
BASE_DIR = Path(__file__).resolve().parent.parent
IMG_DIR = BASE_DIR / "data" / "standardized_images"
LBL_DIR = BASE_DIR / "data" / "standardized_labels"
WEIGHTS_PATH = BASE_DIR / "models" / "faster_rcnn_resnet50.pth"
BATCH_SIZE = 4

def evaluate_model():
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"Evaluating on device: {device}")

    # 1. Load the Dataset
    dataset = SolarDataset(IMG_DIR, LBL_DIR)
    data_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    # 2. Rebuild the ResNet-50 Architecture
    print("Loading architecture and weights...")
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 3) # 3 Classes
    
    # Load your trained weights
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device, weights_only=True))
    model.to(device)
    model.eval() # CRITICAL: Put the model in evaluation mode

    # 3. Initialize the TorchMetrics mAP Calculator
    metric = MeanAveragePrecision(box_format='xyxy', iou_type='bbox')

    print("Running inference and calculating mAP. This may take a minute...")
    
    # 4. The Evaluation Loop
    with torch.no_grad(): # Disable gradient calculation for speed and memory
        for i, (images, targets) in enumerate(data_loader):
            images = list(image.to(device) for image in images)
            
            # Get the AI's predictions
            outputs = model(images)
            
            # Format targets and predictions for TorchMetrics
            formatted_targets = []
            formatted_preds = []
            
            for target, output in zip(targets, outputs):
                formatted_targets.append(
                    dict(boxes=target['boxes'].to(device), labels=target['labels'].to(device))
                )
                formatted_preds.append(
                    dict(
                        boxes=output['boxes'].to(device),
                        scores=output['scores'].to(device),
                        labels=output['labels'].to(device)
                    )
                )
                
            # Feed the data into the calculator
            metric.update(formatted_preds, formatted_targets)
            
            if (i + 1) % 10 == 0:
                print(f"Processed {i + 1} batches...")

    # 5. Compute the Final Official Scores!
    print("\nComputing final metrics...")
    final_metrics = metric.compute()
    
    print("\n" + "="*40)
    print("🎯 FASTER R-CNN (RESNET-50) RESULTS 🎯")
    print("="*40)
    # Convert from 0.xx decimal to standard percentage
    print(f"mAP@50 (Matches YOLO metric) : {final_metrics['map_50'].item() * 100:.2f}%")
    print(f"mAP@50-95 (Strict metric)    : {final_metrics['map'].item() * 100:.2f}%")
    print("="*40)

if __name__ == "__main__":
    evaluate_model()