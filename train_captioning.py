import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os
from tqdm import tqdm
from src.config import (train_dir, captions_train, cap_batch_size, embed_size, hidden_size, num_layers, learning_rate_caption, epochs_caption, device)
from src.caption_dataset import CocoCaptionDataset, collate_fn
from src.model.captioning_model import EncoderCNN, DecoderRNN
from src.utils import Vocabulary
from src.utils import visualize_captioning


def main():
    print("Starting Image Captioning Training with CNN + LSTM...")

    # --- Prepare dataset and dataloader ---
    train_dataset = CocoCaptionDataset(root_dir=train_dir, ann_file=captions_train)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cap_batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )

    vocab_size = len(train_dataset.vocab.stoi)
    print(f"Vocabulary size: {vocab_size}")

    # --- Model setup ---
    encoder = EncoderCNN(embed_size).to(device)
    decoder = DecoderRNN(embed_size, hidden_size, vocab_size, num_layers).to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=train_dataset.vocab.stoi["<PAD>"])
    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=learning_rate_caption
    )

    # --- Training Loop ---
    for epoch in range(epochs_caption):
        encoder.train()
        decoder.train()
        total_loss = 0

        for i, (images, captions, lengths) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}")):
            images, captions = images.to(device), captions.to(device)
            optimizer.zero_grad()

            features = encoder(images)
            outputs = decoder(features, captions[:,:-1])

            targets = captions[:, 1:]
            loss = criterion(outputs.reshape(-1, vocab_size), targets.reshape(-1))

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            if (i + 1) % 100 == 0:
                print(f"Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}")

        print(f"Epoch [{epoch+1}/{epochs_caption}] Average Loss: {total_loss/len(train_loader):.4f}")

    os.makedirs("results", exist_ok=True)
    torch.save({
        'encoder': encoder.state_dict(),
        'decoder': decoder.state_dict(),
        'vocab': train_dataset.vocab.stoi
    }, "results/caption_model.pth")

    print("Model saved at results/caption_model.pth")
    
    image_path = "data/sample_images/val_001.jpg"
    visualize_captioning(image_path, model_path="results/caption_model.pth")

if __name__ == "__main__":
    main()