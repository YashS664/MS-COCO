from pycocotools.coco import COCO
from collections import Counter
import os
import torch
import numpy as np  
from PIL import Image
from nltk.tokenize import word_tokenize
from pycocotools import mask as coco_mask
import matplotlib.pyplot as plt
from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks
from torchvision.ops import masks_to_boxes
import torchvision.transforms as transforms
from src.model.captioning_model import EncoderCNN, DecoderRNN
from src.config import embed_size, hidden_size, num_layers, device


def get_most_common_image_size(data_dir = "coco", ann_dir="instances_train2017.json"):
    ann_path = os.path.join(data_dir, "annotations", ann_dir)
    coco = COCO(ann_path)
    img_ids = coco.getImgIds()
    size_counter = Counter()

    for img_id in img_ids:
        img_info = coco.loadImgs(img_id)[0]
        size = (img_info['height'], img_info["width"])
        size_counter[size] += 1
    
    get_most_common_size = size_counter.most_common(1)[0][0]
    print(f"Most common image size: {get_most_common_size}")
    return get_most_common_size

# def coco_collate_fn(batch_size):
#     images = []
#     targets = [] 

#     for img, anns in batch_size:
#         images.append(img)

#         boxes = []
#         labels = []
#         for ann in anns:
#             x, y, w, h = ann['bbox']
#             boxes.append([x, y, x + w, y + h])
#             labels.append(ann['category_id'])

#         target = {
#             "boxes": torch.as_tensor(boxes, dtype=torch.float32),
#             "labels": torch.as_tensor(labels, dtype=torch.int64)
#         }

#         targets.append(target)

#     return images, targets    

def detection_collate_fn(batch):
    images = []
    targets = [] 

    for img, anns in batch:  # 'batch' is a list of (image, annotations)
        images.append(img)

        boxes = []
        labels = []

        for ann in anns:
            x, y, w, h = ann['bbox']
            if w <= 0 or h <= 0:
                print(f"Skipping invalid box {ann['bbox']}")
                continue

            boxes.append([x, y, x + w, y + h])
            labels.append(ann['category_id'])

            
        target = {}
        if boxes:
            target["boxes"] = torch.as_tensor(boxes, dtype=torch.float32)
            target["labels"] = torch.as_tensor(labels, dtype=torch.int64)
        else:
            # Handle images without annotations
            target["boxes"] = torch.zeros((0, 4), dtype=torch.float32)
            target["labels"] = torch.zeros((0,), dtype=torch.int64)

        targets.append(target)

    return images, targets

###########################################################################################


def decode_segmentation(segmentation, height, width):
    try:
        if isinstance(segmentation, list):
            rles = coco_mask.frPyObjects(segmentation, height, width)
            rle = coco_mask.merge(rles)
            if isinstance(rle, list):
                masks = coco_mask.decode(rles)
                mask = np.any(masks, axis=2).astype(np.uint8)
            else:
                mask = coco_mask.decode(rle)
        elif isinstance(segmentation, dict):
            mask = coco_mask.decode(segmentation)
        else:
            raise TypeError(f"Unexpected segmentation format: {type(segmentation)}")
        return (mask > 0).astype(np.uint8)
    except Exception as e:
        raise RuntimeError(f"Segmentation decode failed: {e}")

class CocoSegmentationDataset(torch.utils.data.Dataset):
    def __init__(self, root, annFile, transform=None):
        self.coco = COCO(annFile)
        self.ids = list(sorted(self.coco.imgs.keys()))
        self.root = root
        self.transform = transform

    def __getitem__(self, index):
        img_id = self.ids[index]
        img_info = self.coco.loadImgs(img_id)[0]
        height, width = img_info["height"], img_info["width"]

        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)

        path = img_info["file_name"]
        img = Image.open(os.path.join(self.root, path)).convert("RGB")

        masks = []
        labels = []
        for ann in anns:
            try:
                mask = decode_segmentation(ann["segmentation"], height, width)
                if mask.ndim == 3:
                    mask = mask.any(axis=2)
                masks.append(mask)
                labels.append(ann["category_id"])
            except Exception as e:
                continue  # silently skip failed masks
        
        if masks:
            masks = np.stack(masks)
            masks_tensor = torch.as_tensor(masks, dtype=torch.uint8)
            boxes = masks_to_boxes(masks_tensor)
            labels_tensor = torch.as_tensor(labels, dtype=torch.int64)
        else:
            masks_tensor = torch.zeros((0, height, width), dtype=torch.uint8)
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)

        if self.transform is not None:
            img = self.transform(img)

        target = {
            "boxes": boxes,
            "labels": labels_tensor,
            "masks": masks_tensor,
            "image_id": torch.tensor([img_id])
        }

        return img, target

    def __len__(self):
        return len(self.ids)

def segmentation_collate_fn(batch):
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets

################################################################################

class Vocabulary:
    def __init__(self, freq_threshold=5):
        self.freq_threshold = freq_threshold
        self.itos = {0:"<PAD>", 1:"<SOS>", 2:"<EOS>", 3:"<UNK>"}
        self.stoi = {v:k for k,v in self.itos.items()}

    def build_vocab(self, captions_list):
        counter = Counter()
        for caption in captions_list:
            tokens = word_tokenize(caption.lower())
            counter.update(tokens)

        for word, freq in counter.items():
            if freq >= self.freq_threshold:
                idx = len(self.itos)
                self.itos[idx] = word 
                self.stoi[word] = idx

    def numericalize(self, text):
        tokens = word_tokenize(text.lower())
        return [self.stoi.get(t, self.stoi["<UNK>"]) for t in tokens] 

def get_transform():
    return transforms.Compose([
        transforms.Resize((224,224)),
        transforms.ToTensor()
    ])

##################################################################################

def visualize_detection(image, prediction):
    """Visualize bounding boxes (Detection)"""
    image = (image * 255).byte().cpu()
    image = image[:3,:,:]
    boxes = prediction["boxes"].cpu()
    labels = [str(l.item()) for l in prediction["labels"]]
    overlay = draw_bounding_boxes(image, boxes=boxes, labels=labels, colors="yellow", width=2)

    plt.figure(figsize=(10, 10))
    plt.imshow(overlay.permute(1, 2, 0))
    plt.title("Detection Prediction")
    plt.axis("off")
    plt.show()

def visualize_segmentation(image, prediction):
    """Visualize segmentation masks (Segmentation)"""
    image = (image * 255).byte().cpu()
    image = image[:3, :, :]
    masks = prediction.get("masks")

    if masks is not None and len(masks) > 0:
        masks = (masks > 0.5).squeeze(1).cpu()
        overlay = draw_segmentation_masks(image, masks=masks, alpha=0.5, colors="red")

        plt.figure(figsize=(10, 10))
        plt.imshow(overlay.permute(1, 2, 0))
        plt.title("Segmentation Prediction")
        plt.axis("off")
        plt.show()
    else:
        print("No masks found for visualization.")

def visualize_captioning(image_path, model_path="results/caption_model.pth"):
    checkpoint = torch.load(model_path, map_location=device)
    vocab_stoi = checkpoint["vocab"]

    vocab = Vocabulary()
    vocab.stoi = vocab_stoi
    vocab.itos = {idx: word for word, idx in vocab_stoi.items()}

    # ---- Initialize models ----
    encoder = EncoderCNN(embed_size).to(device)
    decoder = DecoderRNN(embed_size, hidden_size, len(vocab.stoi), num_layers).to(device)
    encoder.load_state_dict(checkpoint["encoder"])
    decoder.load_state_dict(checkpoint["decoder"])
    encoder.eval()
    decoder.eval()

    # ---- Preprocess image ----
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    # ---- Generate caption ----
    with torch.no_grad():
        features = encoder(image_tensor)
        output_ids = decoder.sample(features)

    predicted_caption = " ".join(
        [vocab.itos[idx] for idx in output_ids if idx not in [0, 1, 2, 3]]
    )

    # ---- Show Image and Caption ----
    plt.imshow(image)
    plt.axis("off")
    plt.title(predicted_caption, fontsize=12, wrap=True)
    plt.show()

    print(f"\n Predicted Caption: {predicted_caption}\n")

    return predicted_caption
