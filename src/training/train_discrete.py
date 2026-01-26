import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from accelerate import Accelerator
from tqdm import tqdm
import pandas as pd
import os
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(project_root))

from src.models.model_discrete import DiscreteDiT

CONFIG = {
    "csv_path": project_root / "data/raw/nanobody_andd_clean.csv",
    "save_dir": project_root / "checkpoints_discrete",
    "batch_size": 32,
    "grad_accumulation": 2,
    "num_epochs": 50,
    "lr": 1e-4,
    "max_len": 128,
    "vocab_size": 33,
    "mask_token_id": 32,
    "pad_token_id": 1,
}

# ================= Tokenizer =================
AA_TO_ID = {
    '<cls>': 0, '<pad>': 1, '<eos>': 2, '<unk>': 3,
    'L': 4, 'A': 5, 'G': 6, 'V': 7, 'S': 8, 'E': 9, 'R': 10, 'T': 11, 'I': 12, 'D': 13,
    'P': 14, 'K': 15, 'Q': 16, 'N': 17, 'F': 18, 'Y': 19, 'M': 20, 'H': 21, 'W': 22, 'C': 23,
    'X': 24, 'B': 25, 'U': 26, 'Z': 27, 'O': 28, '.': 29, '-': 30,
    '<mask>': 32
}


def tokenize(seq, max_len=128):
    seq = seq[:max_len - 2]
    ids = [AA_TO_ID.get(aa, 3) for aa in seq]
    ids = [0] + ids + [2]
    pad_len = max_len - len(ids)

    if pad_len > 0:
        ids = ids + [1] * pad_len
    return torch.tensor(ids).long()


class NanobodyDataset(Dataset):
    def __init__(self, csv_path):
        print(f">>> read CSV: {csv_path}")
        df = pd.read_csv(csv_path)
        self.seqs = df['sequence'].tolist()

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        return tokenize(self.seqs[idx], CONFIG["max_len"])


def train():
    accelerator = Accelerator(gradient_accumulation_steps=CONFIG["grad_accumulation"])
    device = accelerator.device
    os.makedirs(CONFIG["save_dir"], exist_ok=True)

    dataset = NanobodyDataset(CONFIG["csv_path"])
    dataloader = DataLoader(dataset, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=0)

    model = DiscreteDiT(
        vocab_size=CONFIG["vocab_size"],
        hidden_size=512,
        depth=12,
        num_heads=8,
        max_len=CONFIG["max_len"]
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"])
    criterion = nn.CrossEntropyLoss(ignore_index=CONFIG["pad_token_id"])

    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)

    for epoch in range(CONFIG["num_epochs"]):
        model.train()
        total_loss = 0

        if accelerator.is_main_process:
            pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}")
        else:
            pbar = dataloader

        for step, clean_ids in enumerate(pbar):
            B, L = clean_ids.shape

            t_float = torch.rand(B, device=device)

            rand_matrix = torch.rand(B, L, device=device)

            pad_mask = (clean_ids == CONFIG['pad_token_id'])
            rand_matrix[pad_mask] = 0.0

            mask_indices = rand_matrix < t_float.unsqueeze(1)

            noisy_input = clean_ids.clone()
            noisy_input[mask_indices] = CONFIG['mask_token_id']

            t_int = (t_float * 1000).long()

            logits = model(noisy_input, t_int, mask=pad_mask)

            targets = clean_ids.clone()

            loss = criterion(logits.transpose(1, 2), targets)

            accelerator.backward(loss)
            optimizer.step()
            optimizer.zero_grad()

            total_loss += loss.item()
            if accelerator.is_main_process:
                pbar.set_postfix(loss=f"{loss.item():.4f}")

        if accelerator.is_main_process:
            avg_loss = total_loss / len(dataloader)
            print(f"Epoch {epoch + 1} Avg Loss: {avg_loss:.4f}")
            if (epoch + 1) % 10 == 0:
                torch.save(accelerator.unwrap_model(model).state_dict(),
                           f"{CONFIG['save_dir']}/model_discrete_epoch_{epoch + 1}.pth")


if __name__ == "__main__":
    train()