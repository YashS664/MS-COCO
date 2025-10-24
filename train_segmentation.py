import torch
import os
import random
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from src.model.segmentation_model import get_segmentation_model, get_optimizer
from src.config import train_dir, val_dir, instances_train, instances_val, batch_size, device, learning_rate, epochs, num_classes
from src.transforms import get_transforms
from src.utils import CocoSegmentationDataset, segmentation_collate_fn, visualize_segmentation

def main():
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)

    print("Starting Mask R-CNN Segmentation Training...")

    train_dataset = CocoSegmentationDataset(root=train_dir, annFile=instances_train, transform=get_transforms("train"))
    val_dataset = CocoSegmentationDataset(root=val_dir, annFile=instances_val, transform=get_transforms("val"))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=segmentation_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=segmentation_collate_fn)

    model = get_segmentation_model(num_classes=num_classes, fine_tune=True)
    model.to(device)

    optimizer = get_optimizer(model)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        loss_components = {}

        for images, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            total_loss += losses.item()
            for k, v in loss_dict.items():
                loss_components[k] = loss_components.get(k, 0) + v.item()

        print(f"Epoch [{epoch+1}/{epochs}] - Total Loss: {total_loss:.4f}")
        for k, v in loss_components.items():
            print(f"  {k}: {v:.4f}")
        scheduler.step()

    os.makedirs("results", exist_ok=True)
    torch.save(model.state_dict(), "results/maskrcnn_coco.pth")
    print("Model saved at results/maskrcnn_coco.pth")

    model.eval()
    with torch.no_grad():
        images, targets = next(iter(val_loader))
        preds = model([img.to(device) for img in images])

    idx = random.randint(0, len(images) - 1)
    visualize_segmentation(images[idx].cpu(), {k: v.cpu() for k, v in preds[idx].items()}, ground_truth=targets[idx])

if __name__ == "__main__":
    main()