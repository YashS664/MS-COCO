import torch
from torch.utils.data import DataLoader
from nltk.translate.bleu_score import sentence_bleu
from src.model.captioning_model import EncoderCNN, DecoderRNN
from src.caption_dataset import CocoCaptionDataset, collate_fn
from src.config import *
from src.utils import Vocabulary
from tqdm import tqdm


@torch.no_grad()
def evaluate_captioning(model_path="results/caption_model.pth"):
    # ---- Load checkpoint ----
    checkpoint = torch.load(model_path, map_location=device)
    
    # ---- Rebuild vocabulary ----
    vocab_stoi = checkpoint["vocab"]
    vocab = Vocabulary()
    vocab.stoi = vocab_stoi
    vocab.itos = {idx: word for word, idx in vocab_stoi.items()}
    
    # ---- Initialize model ----
    encoder = EncoderCNN(embed_size).to(device)
    decoder = DecoderRNN(embed_size, hidden_size, vocab_size=len(vocab.stoi), num_layers=num_layers).to(device)
    encoder.load_state_dict(checkpoint["encoder"])
    decoder.load_state_dict(checkpoint["decoder"])

    encoder.eval()
    decoder.eval()

    # ---- Validation dataset ----
    val_dataset = CocoCaptionDataset(root_dir=val_dir, ann_file=captions_val, transform=None)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

    print("Starting evaluation...")

    bleu_scores = []

    for images, captions, _ in tqdm(val_loader, desc="Evaluating"):
        images = images.to(device)

        # Generate caption
        features = encoder(images)
        output_ids = decoder.sample(features)
        predicted_caption = " ".join([vocab.itos[idx] for idx in output_ids if idx not in [0, 1, 2, 3]])

        # Ground truth caption
        reference_caption = " ".join([vocab.itos[idx.item()] for idx in captions[0] if idx.item() not in [0, 1, 2, 3]])

        # BLEU score
        bleu = sentence_bleu([reference_caption.split()], predicted_caption.split())
        bleu_scores.append(bleu)

    avg_bleu = sum(bleu_scores) / len(bleu_scores)
    print(f"\n Average BLEU Score: {avg_bleu:.4f}\n")


if __name__ == "__main__":
    evaluate_captioning()
