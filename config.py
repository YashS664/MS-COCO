import os
import torch

seed = 42
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
data_dir = os.path.join(base_dir, "coco")
train_dir = os.path.join(data_dir, "train2017")
val_dir = os.path.join(data_dir, "val2017")
ann_dir = os.path.join(data_dir, "annotations")

instances_train = os.path.join(ann_dir, "instances_train2017.json")
instances_val = os.path.join(ann_dir, "instances_val2017.json")
captions_train = os.path.join(ann_dir, "captions_train2017.json")
captions_val = os.path.join(ann_dir, "captions_val2017.json")


batch_size = 4
learning_rate = 0.001
epochs = 1
num_classes = 91
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

cap_batch_size = 32
embed_size = 256
hidden_size = 512
num_layers = 1
learning_rate_caption = 1e-3
epochs_caption = 10