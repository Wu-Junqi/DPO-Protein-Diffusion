import torch
import os
import sys
import pandas as pd
import numpy as np
from tqdm import tqdm
from pathlib import Path
from transformers import AutoTokenizer, EsmForProteinFolding
import torch.nn.functional as F

project_root = Path(__file__).resolve().parent
sys.path.append(str(project_root))

from src.models.model_discrete import DiscreteDiT

CONFIG = {
    "model_path": project_root / "checkpoints_discrete/model_discrete.pth",
    "output_csv": project_root / "data/processed/dpo_candidates.csv",
    "num_samples": 1000,
    "seq_len": 128,
    "batch_size": 16,
    "esmfold_model": "facebook/esmfold_v1",
}

# Tokenizer
AA_TO_ID = {
    '<cls>': 0, '<pad>': 1, '<eos>': 2, '<unk>': 3,
    'L': 4, 'A': 5, 'G': 6, 'V': 7, 'S': 8, 'E': 9, 'R': 10, 'T': 11, 'I': 12, 'D': 13,
    'P': 14, 'K': 15, 'Q': 16, 'N': 17, 'F': 18, 'Y': 19, 'M': 20, 'H': 21, 'W': 22, 'C': 23,
    'X': 24, 'B': 25, 'U': 26, 'Z': 27, 'O': 28, '.': 29, '-': 30,
    '<mask>': 32
}
ID_TO_AA = {v: k for k, v in AA_TO_ID.items()}


def decode_seq(ids):
    aas = []
    for idx in ids:
        token = ID_TO_AA.get(idx.item(), 'X')
        if token in ['<cls>', '<pad>', '<eos>', '<mask>', '<unk>']:
            continue
        aas.append(token)
    return "".join(aas)


def clean_sequence(seq):
    valid_aa = set("ACDEFGHIKLMNPQRSTVWY")
    return "".join([aa for aa in seq if aa in valid_aa])


# ================= generate_batch =================

@torch.no_grad()
def generate_batch(model, batch_size, device):
    min_len = 110
    max_len = 126

    x = torch.full((batch_size, CONFIG["seq_len"]), 32, device=device).long()

    for i in range(batch_size):
        target_len = torch.randint(min_len, max_len + 1, (1,)).item()

        x[i, target_len - 1] = 2

        if target_len < CONFIG["seq_len"]:
            x[i, target_len:] = 1

    steps = 50

    for step in range(steps):
        t_curr = 1.0 - (step / steps)
        t_next = 1.0 - ((step + 1) / steps)
        t_input = torch.full((batch_size,), t_curr * 1000, device=device).long()

        protected_mask = (x == 1) | (x == 2)

        pad_mask = (x == 1)

        logits = model(x, t_input, mask=pad_mask)
        probs = F.softmax(logits, dim=-1)
        pred_ids = torch.distributions.Categorical(probs).sample()
        confidence = probs.gather(1, pred_ids.unsqueeze(-1)).squeeze(-1)

        num_masked = int(t_next * CONFIG["seq_len"])

        confidence = confidence + torch.randn_like(confidence) * 0.1

        confidence[protected_mask] = 10000.0

        _, mask_indices = torch.topk(confidence, num_masked, dim=1, largest=False)

        x_new = pred_ids.clone()
        x_new.scatter_(1, mask_indices, 32)

        x = torch.where(protected_mask, x, x_new)

    logits = model(x, torch.zeros((batch_size,), device=device).long())
    final_ids = torch.argmax(logits, dim=-1)
    x = torch.where(x == 32, final_ids, x)

    seqs = [decode_seq(s) for s in x]
    return seqs


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f">>> Device: {device}")

    # --- Load Generator ---
    print(">>> Loading Discrete DiT...")
    generator = DiscreteDiT(33, 512, 12, 8, CONFIG["seq_len"]).to(device)

    if not os.path.exists(CONFIG["model_path"]):
        checkpoints = list(Path(CONFIG['model_path']).parent.glob("*.pth"))
        latest = max(checkpoints, key=os.path.getctime)
        CONFIG["model_path"] = latest

    generator.load_state_dict(torch.load(CONFIG["model_path"], map_location=device))
    generator.eval()

    # --- Load Evaluator (ESMFold) ---
    print(">>> Loading ESMFold (Scorer)...")
    tokenizer = AutoTokenizer.from_pretrained(CONFIG["esmfold_model"])
    scorer = EsmForProteinFolding.from_pretrained(CONFIG["esmfold_model"], low_cpu_mem_usage=True).to(device)
    scorer.trunk.set_chunk_size(64)
    scorer.eval()

    results = []

    print(f">>> Generating {CONFIG['num_samples']} samples for DPO...")

    num_batches = CONFIG["num_samples"] // CONFIG["batch_size"] + 1

    for _ in tqdm(range(num_batches)):
        # 1. Generate
        seqs = generate_batch(generator, CONFIG["batch_size"], device)

        # 2. Score
        for seq in seqs:
            clean_seq = clean_sequence(seq)
            if len(clean_seq) < 50: continue

            with torch.no_grad():
                inputs = tokenizer([clean_seq], return_tensors="pt", add_special_tokens=False)
                inputs = {k: v.to(device) for k, v in inputs.items()}
                try:
                    outputs = scorer(**inputs)
                    plddt = outputs.plddt.cpu().numpy()[0]
                    avg_plddt = np.mean(plddt)

                    results.append({
                        "sequence": clean_seq,
                        "plddt": avg_plddt
                    })
                except Exception:
                    continue

    # Save
    df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(CONFIG["output_csv"]), exist_ok=True)
    df.to_csv(CONFIG["output_csv"], index=False)


if __name__ == "__main__":
    main()