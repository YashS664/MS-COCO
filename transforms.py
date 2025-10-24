from torchvision import transforms
from src.utils import get_most_common_image_size
import torch
from src.config import data_dir

def get_transforms(mode="train"):
    target_size = get_most_common_image_size(data_dir=data_dir)

    base = [
        transforms.Resize(target_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],                       
                          std=[0.229, 0.224, 0.225])
        ]

    if mode == "train":
        aug = [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(degrees=7),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.RandomAffine(0, shear=10, scale=(0.8, 1.2)),
        ]
        return transforms.Compose(aug + base)
    else:
        return transforms.Compose(base)