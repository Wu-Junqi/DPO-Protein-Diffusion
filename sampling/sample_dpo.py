import torch
import os
import sys
import pandas as pd
import numpy as np
from tqdm import tqdm
from pathlib import Path
import torch.nn.functional as F

import esm

project_root = Path(__file__).resolve().parent
sys.path.append(str(project_root))

from src.models.model_discrete import DiscreteDiT

CONFIG = {
    "models": {
        "Baseline": project_root / "checkpoints_discrete/model_discrete.pth",

        # "DPO_Ep1": project_root / "checkpoints_dpo_structure/dpo_model_epoch_1.pth",
        # "DPO_Ep2": project_root / "checkpoints_dpo_structure/dpo_model_epoch_2.pth",
        # "DPO_Ep3": project_root / "checkpoints_dpo_structure/dpo_model_epoch_3.pth",
        # "DPO_Ep4": project_root / "checkpoints_dpo_structure/dpo_model_epoch_4.pth",
        # "DPO_Ep5": project_root / "checkpoints_dpo_structure/dpo_model_epoch_5.pth",
        # "DPO_Ep10": project_root / "checkpoints_dpo_structure/dpo_model_epoch_10.pth",
        # "DPO_Ep50": project_root / "checkpoints_dpo_structure/dpo_model_epoch_50.pth",
        # "DPO_Ep100": project_root / "checkpoints_dpo_structure/dpo_model_epoch_100.pth",

        "Ep10": project_root / "checkpoints/dpo_solubility/dpo_model_epoch_10.pth",
        "Ep20": project_root / "checkpoints/dpo_solubility/dpo_model_epoch_20.pth",
        "Ep30": project_root / "checkpoints/dpo_solubility/dpo_model_epoch_30.pth",
        "Ep40": project_root / "checkpoints/dpo_solubility/dpo_model_epoch_40.pth",
        "Ep50": project_root / "checkpoints/dpo_solubility/dpo_model_epoch_50.pth",
        "Ep60": project_root / "checkpoints/dpo_solubility/dpo_model_epoch_60.pth",
        "Ep70": project_root / "checkpoints/dpo_solubility/dpo_model_epoch_70.pth",
        "Ep80": project_root / "checkpoints/dpo_solubility/dpo_model_epoch_80.pth",
        "Ep90": project_root / "checkpoints/dpo_solubility/dpo_model_epoch_90.pth",
        "Ep100": project_root / "checkpoints/dpo_solubility/dpo_model_epoch_100.pth",
    },
    "output_csv": project_root / "results/dpo_comparison_structure_final.csv",
    "samples_per_model": 1000,
    "seq_len": 128,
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
        if token in ['<cls>', '<pad>', '<eos>', '<mask>', '<unk>']: continue
        aas.append(token)
    return "".join(aas)


def clean_sequence(seq):
    valid_aa = set("ACDEFGHIKLMNPQRSTVWY")
    return "".join([aa for aa in seq if aa in valid_aa])


@torch.no_grad()
def generate_samples(model_path, num_samples, device):
    print(f">>> Loading Generator: {model_path.name}...")

    model = DiscreteDiT(33, 512, 12, 8, CONFIG["seq_len"]).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    # Sampling Logic
    min_len, max_len = 110, 126
    x = torch.full((num_samples, CONFIG["seq_len"]), 32, device=device).long()

    for i in range(num_samples):
        target_len = torch.randint(min_len, max_len + 1, (1,)).item()
        x[i, target_len - 1] = 2
        if target_len < CONFIG["seq_len"]: x[i, target_len:] = 1

    steps = 50
    for step in range(steps):
        t_curr = 1.0 - (step / steps)
        t_next = 1.0 - ((step + 1) / steps)
        t_input = torch.full((num_samples,), t_curr * 1000, device=device).long()

        protected_mask = (x == 1) | (x == 2)
        pad_mask = (x == 1)

        logits = model(x, t_input, mask=pad_mask)
        probs = F.softmax(logits, dim=-1)
        pred_ids = torch.distributions.Categorical(probs).sample()
        confidence = probs.gather(1, pred_ids.unsqueeze(-1)).squeeze(-1)

        confidence[protected_mask] = 10000.0
        num_masked = int(t_next * CONFIG["seq_len"])
        confidence += torch.randn_like(confidence) * 0.1
        _, mask_indices = torch.topk(confidence, num_masked, dim=1, largest=False)

        x_new = pred_ids.clone()
        x_new.scatter_(1, mask_indices, 32)
        x = torch.where(protected_mask, x, x_new)

    logits = model(x, torch.zeros((num_samples,), device=device).long())
    final_ids = torch.argmax(logits, dim=-1)
    x = torch.where(x == 32, final_ids, x)
    return [decode_seq(s) for s in x]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Load Native ESMFold
    print(">>> Loading Native ESMFold from local cache...")
    scorer = esm.pretrained.esmfold_v1()
    scorer = scorer.eval().to(device)
    scorer.set_chunk_size(64)

    all_results = []

    # 2. Loop through models
    for model_name, path in CONFIG["models"].items():
        if not path.exists():
            print(f" {model_name} not found at {path}, skipping.")
            continue

        # Generate
        raw_seqs = generate_samples(path, CONFIG["samples_per_model"], device)

        print(f">>> Scoring {model_name} with ESMFold...")
        for seq in tqdm(raw_seqs):
            clean = clean_sequence(seq)
            if len(clean) < 10: continue

            try:
                with torch.no_grad():
                    output = scorer.infer(clean)
                    plddt = output["mean_plddt"].item()

                all_results.append({
                    "Model": model_name,
                    "Sequence": clean,
                    "Length": len(clean),
                    "pLDDT": plddt
                })
            except Exception as e:
                print(f"Skipping seq due to error: {e}")
                continue

        temp_df = pd.DataFrame(all_results)
        temp_df.to_csv(CONFIG["output_csv"], index=False)
        print(f"Saved progress to {CONFIG['output_csv']}")

    # 3. Final Save & Stats
    df = pd.DataFrame(all_results)
    df.to_csv(CONFIG["output_csv"], index=False)

    print("\n" + "=" * 40)
    print("FINAL RESULTS SUMMARY:")
    print(df.groupby("Model")["pLDDT"].describe()[['count', 'mean', 'std', 'min', 'max']])
    print("=" * 40)
    print(f" Results saved to {CONFIG['output_csv']}")


if __name__ == "__main__":
    main()