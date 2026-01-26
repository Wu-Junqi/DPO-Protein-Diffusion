import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from accelerate import Accelerator
from tqdm import tqdm
import json
import os
import sys
import random
import numpy as np
import argparse
from pathlib import Path


project_root = Path(__file__).resolve().parent.parent if "src" in str(Path(__file__)) else Path(
    __file__).resolve().parent
sys.path.append(str(project_root))

try:
    from src.models.model_discrete import DiscreteDiT
except ImportError:
    # Fallback for flat directory structure
    try:
        from model_discrete import DiscreteDiT
    except ImportError:
        print(" Warning: Could not import DiscreteDiT. Please ensure src/models/ exists.")


# ==========================================
# 2. (Task Dispatcher)
# ==========================================
class Config:
    base_model_path = project_root / "checkpoints_discrete/model_discrete.pth"
    batch_size = 16
    grad_accumulation = 2
    num_epochs = 100
    lr = 1e-6
    beta = 0.1

    lambda_kl = 0.05
    lambda_valid = 1.0
    valid_threshold = 0.95

    TASKS = {
        "solubility": {
            "name": "Solubility_Opt_Run",
            "data_path": project_root / "data/processed/dpo_data_solubility.json",
            "save_dir": project_root / "checkpoints_dpo_solubility",
            "save_interval": 10
        },
        "structure": {
            "name": "Structure_Opt_Run",
            "data_path": project_root / "data/processed/dpo_pairs_structure.json",
            "save_dir": project_root / "checkpoints_dpo_structure",
            "save_interval": 1
        }
    }


# ==========================================
AA_TO_ID = {
    '<cls>': 0, '<pad>': 1, '<eos>': 2, '<unk>': 3,
    'L': 4, 'A': 5, 'G': 6, 'V': 7, 'S': 8, 'E': 9, 'R': 10, 'T': 11, 'I': 12, 'D': 13,
    'P': 14, 'K': 15, 'Q': 16, 'N': 17, 'F': 18, 'Y': 19, 'M': 20, 'H': 21, 'W': 22, 'C': 23,
    'X': 24, 'B': 25, 'U': 26, 'Z': 27, 'O': 28, '.': 29, '-': 30,
    '<mask>': 32
}
ID_TO_AA = {v: k for k, v in AA_TO_ID.items()}
VALID_AA_IDS = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tokenize(seq, max_len=128):
    ids = [AA_TO_ID.get(aa, 3) for aa in seq]
    ids = [0] + ids + [2]
    pad_len = max_len - len(ids)
    if pad_len > 0: ids = ids + [1] * pad_len
    return torch.tensor(ids[:max_len]).long()


def decode_seq(ids):
    aas = []
    for idx in ids:
        if idx.item() in [0, 1, 2, 32]: continue
        aas.append(ID_TO_AA.get(idx.item(), '?'))
    return "".join(aas)


class PairDataset(Dataset):
    def __init__(self, json_path):
        if not os.path.exists(json_path):
            print(f" Error: Data file not found at {json_path}")
            print("Please ensure you have placed the CSV/JSON in the correct directory.")
            raise FileNotFoundError(f"{json_path}")

        print(f"Loading data from: {json_path}")
        with open(json_path, 'r') as f:
            self.pairs = json.load(f)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        item = self.pairs[idx]
        win_seq = item.get('chosen', item.get('winner_seq'))
        lose_seq = item.get('rejected', item.get('loser_seq'))

        return {
            "winner": tokenize(win_seq),
            "loser": tokenize(lose_seq)
        }


def build_mask_and_t_for_pair(winner_ids, loser_ids, device):
    winner_ids = winner_ids.to(device)
    loser_ids = loser_ids.to(device)
    B, L = winner_ids.shape

    pad_w = (winner_ids == 1)
    pad_l = (loser_ids == 1)
    pad_union = pad_w | pad_l

    t_float = torch.rand(B, device=device)
    t_int = (t_float * 1000).long()

    rand_matrix = torch.rand(B, L, device=device)
    rand_matrix[pad_union] = 0.0

    mask_indices = rand_matrix < t_float.unsqueeze(1)
    return t_int, mask_indices, pad_w, pad_l


def get_batch_metrics(model, input_ids, t_int, mask_indices, pad_mask, mask_id=32):
    noisy_input = input_ids.clone()
    noisy_input[mask_indices] = mask_id

    logits = model(noisy_input, t_int, mask=pad_mask)

    loss_fct = nn.CrossEntropyLoss(reduction='none', ignore_index=1)
    per_token_loss = loss_fct(logits.transpose(1, 2), input_ids)

    mask_float = mask_indices.float()
    token_logps = -per_token_loss * mask_float
    sum_logps = token_logps.sum(dim=1) / (mask_float.sum(dim=1) + 1e-6)

    return sum_logps, logits


@torch.no_grad()
def check_generation_quality(model, device):
    model.eval()
    x = torch.full((1, 128), 32, device=device).long()
    x[0, 115:] = 1
    steps = 20
    for step in range(steps):
        t = torch.full((1,), (1 - step / steps) * 1000, device=device).long()
        logits = model(x, t, mask=(x == 1))
        probs = F.softmax(logits, dim=-1)
        pred = torch.argmax(probs, dim=-1)

        mask_ratio = 1.0 - (step + 1) / steps
        conf = probs.gather(1, pred.unsqueeze(-1)).squeeze(-1)
        conf[x == 1] = 999.
        _, idx = torch.topk(conf, int(mask_ratio * 128), largest=False)
        x_new = pred.clone()
        x_new.scatter_(1, idx, 32)
        x = torch.where((x == 1), x, x_new)

    final_logits = model(x, torch.zeros((1,), device=device).long())
    final = torch.argmax(final_logits, dim=-1)
    x = torch.where(x == 32, final, x)

    seq = decode_seq(x[0])
    model.train()
    return seq


def train(task_name):
    if task_name not in Config.TASKS:
        raise ValueError(f"Unknown task: {task_name}. Choose from {list(Config.TASKS.keys())}")

    task_config = Config.TASKS[task_name]

    set_seed(42)
    accelerator = Accelerator(gradient_accumulation_steps=Config.grad_accumulation)
    device = accelerator.device
    os.makedirs(task_config["save_dir"], exist_ok=True)

    print(f"\n>>>Starting Experiment: {task_config['name']}")
    print(f">>> Task: {task_name}")
    print(f">>> Data: {task_config['data_path']}")
    print(f">>> Saving to: {task_config['save_dir']}")

    # Dataset
    dataset = PairDataset(task_config["data_path"])
    dataloader = DataLoader(dataset, batch_size=Config.batch_size, shuffle=True, num_workers=4, pin_memory=True)

    # Models
    print(">>> Loading Policy Model...")
    policy_model = DiscreteDiT(33, 512, 12, 8, 128)

    # Base model path check
    if not os.path.exists(Config.base_model_path):
        print(f" Warning: Base model not found at {Config.base_model_path}")
        print("Using random initialization")
    else:
        print(f"Load weights from: {Config.base_model_path}")
        policy_model.load_state_dict(torch.load(Config.base_model_path, map_location='cpu'))

    policy_model.to(device)

    print(">>> Loading Ref Model...")
    ref_model = DiscreteDiT(33, 512, 12, 8, 128)
    if os.path.exists(Config.base_model_path):
        ref_model.load_state_dict(torch.load(Config.base_model_path, map_location='cpu'))
    ref_model.to(device)
    ref_model.eval()
    for p in ref_model.parameters(): p.requires_grad = False

    optimizer = torch.optim.AdamW(policy_model.parameters(), lr=Config.lr)
    policy_model, optimizer, dataloader = accelerator.prepare(policy_model, optimizer, dataloader)
    valid_ids_tensor = torch.tensor(VALID_AA_IDS, device=device)

    print(">>> Start Training...")

    for epoch in range(Config.num_epochs):
        policy_model.train()
        epoch_dpo_loss = 0
        epoch_rewards = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}")

        for batch in pbar:
            winner_ids = batch['winner']
            loser_ids = batch['loser']

            t_int, mask_indices, pad_w, pad_l = build_mask_and_t_for_pair(winner_ids, loser_ids, device)

            policy_w_logps, policy_w_logits = get_batch_metrics(policy_model, winner_ids, t_int, mask_indices, pad_w)
            policy_l_logps, _ = get_batch_metrics(policy_model, loser_ids, t_int, mask_indices, pad_l)

            with torch.no_grad():
                ref_w_logps, ref_w_logits = get_batch_metrics(ref_model, winner_ids, t_int, mask_indices, pad_w)
                ref_l_logps, _ = get_batch_metrics(ref_model, loser_ids, t_int, mask_indices, pad_l)

            # DPO Loss
            pi_diff = policy_w_logps - policy_l_logps
            ref_diff = ref_w_logps - ref_l_logps
            logits = pi_diff - ref_diff
            dpo_loss = -F.logsigmoid(Config.beta * logits).mean()

            # Penalty Terms
            ref_probs = F.softmax(ref_w_logits, dim=-1)
            policy_logprobs = F.log_softmax(policy_w_logits, dim=-1)
            kl_per_token = (ref_probs * (torch.log(ref_probs + 1e-9) - policy_logprobs)).sum(dim=-1)
            mask_float = mask_indices.float()
            kl_loss = (kl_per_token * mask_float).sum() / (mask_float.sum() + 1e-6)

            policy_probs = F.softmax(policy_w_logits, dim=-1)
            valid_mass = policy_probs[..., valid_ids_tensor].sum(dim=-1)
            valid_penalty_per_token = F.relu(Config.valid_threshold - valid_mass)
            valid_loss = (valid_penalty_per_token * mask_float).mean()

            total_loss = dpo_loss + (Config.lambda_kl * kl_loss) + (Config.lambda_valid * valid_loss)

            accelerator.backward(total_loss)
            accelerator.clip_grad_norm_(policy_model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

            reward_margin = (pi_diff - ref_diff).mean().item()
            epoch_dpo_loss += dpo_loss.item()
            epoch_rewards += reward_margin

            pbar.set_postfix(margin=f"{reward_margin:.3f}", loss=f"{dpo_loss.item():.3f}")

        # End Epoch Logging
        if accelerator.is_main_process:
            avg_margin = epoch_rewards / len(dataloader)
            print(f"Margin: {avg_margin:.4f}")

            if (epoch + 1) % task_config["save_interval"] == 0 or (epoch + 1) == Config.num_epochs:
                save_name = f"{task_config['save_dir']}/dpo_model_epoch_{epoch + 1}.pth"
                torch.save(accelerator.unwrap_model(policy_model).state_dict(), save_name)
                print(f"Checkpoint saved: {save_name}")

            sample = check_generation_quality(policy_model, device)
            print(f"Sample: {sample[:40]}...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Discrete Diffusion DPO Training")
    parser.add_argument("--task", type=str, required=True, choices=["solubility", "structure"],
                        help="Choose the alignment task: 'solubility' or 'structure'")
    args = parser.parse_args()

    train(args.task)