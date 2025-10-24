import torch
import os 
from torch.utils.data import DataLoader
from torchvision.datasets import CocoDetection
from src.transforms import get_transforms
from src.config import base_dir, data_dir, train_dir, val_dir, ann_dir, instances_train, instances_val, batch_size, device, learning_rate, epochs, num_classes
from src.model.detection_model import get_detection_model
from src.utils import detection_collate_fn
from src.utils import visualize_detection

def main():
    print("Starting Detection Training...")

    train_transform = get_transforms("train")
    val_transform = get_transforms("val")

    train_dataset = CocoDetection(root=train_dir, annFile=instances_train, transform=train_transform)
    val_dataset = CocoDetection(root=val_dir, annFile=instances_val, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=detection_collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=detection_collate_fn)

    model = get_detection_model(num_classes=num_classes, fine_tune=True)
    model.to(device)


    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop 
    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for images, targets in train_loader:
            images  = [img.to(device) for img in images]

            new_targets = []
            for t in targets:
                new_target = {}
                for k,v in t.items():
                    if isinstance(v, torch.Tensor):
                        new_target[k] = v.to(device)
                    else:
                        new_target[k] = v
                
                new_targets.append(new_target)
            
            targets = new_targets
            
            optimizer.zero_grad()
            loss_dict =  model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            losses.backward()
            optimizer.step()

            total_loss += losses.item()

        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {total_loss:.4f}")
    
    os.makedirs("results", exist_ok=True)
    save_path = "results/fasterrcnn_coco.pth"
    torch.save(model.state_dict(), save_path)
    print(f"Model saved at {save_path}")
                       
    print("Training done!")

    model.eval()
    with torch.no_grad():
        images, targets = next(iter(val_loader))
        preds = model([img.to(device) for img in images])

    visualize_detection(images[0], preds[0])

if __name__ == "__main__":
    main()