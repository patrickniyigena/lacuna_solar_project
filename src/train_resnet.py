import os
import torch
import cv2
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from pathlib import Path
from tqdm import tqdm


# --- Configuration ---
BASE_DIR = Path(__file__).resolve().parent.parent
IMG_DIR = BASE_DIR / "data" / "standardized_images"
LBL_DIR = BASE_DIR / "data" / "standardized_labels"
BATCH_SIZE = 4  # Keep it small for the RTX 2050
EPOCHS = 10

class SolarDataset(Dataset):
    def __init__(self, image_dir, label_dir):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.images = [f for f in os.listdir(image_dir) if f.endswith('.jpg') or f.endswith('.png')]

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.image_dir, img_name)
        label_path = os.path.join(self.label_dir, img_name.rsplit('.', 1)[0] + '.txt')

        # Load image
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        height, width, _ = img.shape
        
        # Convert image to PyTorch Tensor (Channels, Height, Width)
        img_tensor = torch.as_tensor(img, dtype=torch.float32).permute(2, 0, 1) / 255.0

        boxes = []
        labels = []
        
        # Load and convert YOLO labels to Faster R-CNN format
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    class_id, x_center, y_center, w, h = map(float, line.strip().split())
                    
                    # Convert normalized YOLO to absolute VOC format
                    xmin = (x_center - w / 2) * width
                    xmax = (x_center + w / 2) * width
                    ymin = (y_center - h / 2) * height
                    ymax = (y_center + h / 2) * height
                    
                    boxes.append([xmin, ymin, xmax, ymax])
                    # Faster R-CNN reserves 0 for 'background', so we shift your classes up by 1
                    labels.append(int(class_id) + 1) 

        # Handle empty images (no panels found in this specific crop)
        if len(boxes) == 0:
            boxes = torch.empty((0, 4), dtype=torch.float32)
            labels = torch.empty((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)

        target = {"boxes": boxes, "labels": labels}
        return img_tensor, target

    def __len__(self):
        return len(self.images)

# Collate function handles varying numbers of bounding boxes per image
def collate_fn(batch):
    return tuple(zip(*batch))

def train_resnet():
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"Training on device: {device}")

    # 1. Load the Dataset
    dataset = SolarDataset(IMG_DIR, LBL_DIR)
    data_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

    # 2. Initialize Faster R-CNN with a ResNet-50 Backbone
    print("Loading ResNet-50 backbone...")
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
    
    # 3. Modify the output layer (Background = 0, Panel = 1, Boiler = 2) -> 3 Total Classes
    num_classes = 3 
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    model.to(device)

    # 4. Set up the Optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)

    # 5. The Training Loop
    print("Starting ResNet-50 Training...")
    for epoch in tqdm(range(EPOCHS)):
        model.train()
        epoch_loss = 0
        
        for i, (images, targets) in enumerate(data_loader):
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            # Forward pass calculates the loss
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            epoch_loss += losses.item()

            # Backward pass updates the weights
            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            if i % 10 == 0:
                print(f"Epoch [{epoch+1}/{EPOCHS}] | Batch {i} | Loss: {losses.item():.4f}")
                
        print(f"--- Epoch {epoch+1} Completed | Average Loss: {epoch_loss/len(data_loader):.4f} ---")

    # Save the final ResNet weights
    os.makedirs(BASE_DIR / "models", exist_ok=True)
    torch.save(model.state_dict(), BASE_DIR / "models" / "faster_rcnn_resnet50.pth")
    print("✅ Training Complete! ResNet-50 weights saved to models/faster_rcnn_resnet50.pth")

if __name__ == "__main__":
    train_resnet()