import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CocoDetection
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.transform import GeneralizedRCNNTransform
from torchvision.ops import box_iou
from src.transforms import get_transforms
from src.config import val_dir, instances_val, batch_size, device, num_classes
from src.model.detection_model import get_detection_model
from src.utils import coco_collate_fn
import numpy as np
from tqdm import tqdm

def evaluate_model(model_path):
    print("Starting Detection Validation...")
    val_transform = get_transforms("val")
    val_dataset = CocoDetection(root=val_dir, annFile=instances_val, transform=val_transform)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=coco_collate_fn)

    model = get_detection_model(num_classes=num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    print("Model loaded from {model_path}")

    #Evaluate
    all_ious = []
    with torch.no_grad():
        for images, targets in tqdm(val_loader, desc="Evaluating"):
            images = [img.to(device) for img in images]

            outputs = model(images)

            for output, target in zip(outputs, targets):
                if len(output["boxes"]) == 0 or len(target["boxes"]) == 0:
                    continue
                ious = box_iou(output["boxes"].cpu(), target["boxes"].cpu())
                max_ious = ious.max(dim=1).values
                all_ious.extend(max_ious.tolist())

    mean_iou = np.mean(all_ious) if len(all_ious) > 0 else 0.0
    print("Mean IoU (bounding boxes): {mean_iou:.4f}")

    return {"mean_iou": mean_iou}

if __name__ == "__main__":
    model_path = "results/fasterrcnn_coco.pth"
    results = evaluate_model(model_path)
    print("Evaluation Complete:", results)
