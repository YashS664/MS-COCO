import torch
from torch.utils.data import Dataset
from PIL import Image
import os
import json
from nltk.tokenize import word_tokenize
from torchvision import transforms
from src.utils import Vocabulary

class CocoCaptionDataset(Dataset):
    def __init__(self, root_dir, ann_file, freq_threshold=5, transform=None, vocab=None):
        self.root_dir = root_dir
        self.ann_file = ann_file
        self.transform = transform if transform else self.get_transform()

        # Load COCO captions
        with open(ann_file, "r") as f:
            data = json.load(f)
        self.annotations = data["annotations"]
        self.images = {img["id"]: img["file_name"] for img in data["images"]}

        self.vocab = vocab if vocab else Vocabulary(freq_threshold)
        if vocab is None:
            captions_list = [ann['caption'] for ann in self.annotations]
            self.vocab.build_vocab(captions_list)

    def get_transform(self):
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        ann = self.annotations[idx]
        img_id = ann["image_id"]
        caption = ann["caption"]

        img_path = os.path.join(self.root_dir, self.images[img_id])
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        caption_tokens = [self.vocab.stoi["<SOS>"]] + \
                         self.vocab.numericalize(caption) + \
                         [self.vocab.stoi["<EOS>"]]
        caption_tensor = torch.tensor(caption_tokens, dtype=torch.long)

        return image, caption_tensor

def collate_fn(batch):
    batch.sort(key=lambda x: len(x[1]), reverse=True)
    images, captions = zip(*batch)
    images = torch.stack(images, 0)

    lengths = [len(caption) for caption in captions]
    max_len = max(lengths)

    padded_captions = torch.zeros(len(captions), max_len, dtype=torch.long)
    for i, caption in enumerate(captions):
        padded_captions[i, :lengths[i]] = caption[:lengths[i]]

    return images, padded_captions, lengths
