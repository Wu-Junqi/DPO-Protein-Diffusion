import pandas as pd
import json
import random
from pathlib import Path
from collections import defaultdict

project_root = Path(__file__).resolve().parent
input_csv = project_root / "data/processed/dpo_candidates.csv"
output_json = project_root / "data/processed/dpo_pairs_structure.json"


def build_structure_pairs():
    print(f">>> Loading candidates from {input_csv}...")
    df = pd.read_csv(input_csv)

    df['length'] = df['sequence'].apply(len)

    pairs = []

    max_usage = 3
    winner_used = defaultdict(int)
    loser_used = defaultdict(int)

    unique_lengths = sorted(df['length'].unique())
    print(f"Found lengths: {unique_lengths}")

    total_bins_processed = 0

    for length in unique_lengths:
        group = df[df['length'] == length]

        if len(group) < 5:
            continue

        high_thresh = group['plddt'].quantile(0.80)
        low_thresh = group['plddt'].quantile(0.20)

        winners = group[group['plddt'] >= high_thresh].to_dict('records')
        losers = group[group['plddt'] <= low_thresh].to_dict('records')

        if not winners or not losers:
            continue

        potential_pairs = len(winners) * len(losers)
        max_per_bin = min(200, int(potential_pairs * 0.5))
        max_per_bin = max(10, max_per_bin)

        min_margin = 0.05

        count = 0
        attempts = 0
        max_attempts = max_per_bin * 50

        while count < max_per_bin and attempts < max_attempts:
            attempts += 1

            w = random.choice(winners)
            l = random.choice(losers)

            if w['sequence'] == l['sequence']:
                continue

            delta = w['plddt'] - l['plddt']
            if delta < min_margin:
                continue

            if winner_used[w['sequence']] >= max_usage:
                continue
            if loser_used[l['sequence']] >= max_usage:
                continue

            pairs.append({
                "winner_seq": w['sequence'],
                "loser_seq": l['sequence'],
                "winner_score": w['plddt'],
                "loser_score": l['plddt'],
                "length_bin": int(length),
                "delta_score": float(delta)
            })

            winner_used[w['sequence']] += 1
            loser_used[l['sequence']] += 1
            count += 1

        if count > 0:
            total_bins_processed += 1
            print(f"Len {length}: Pool(W={len(winners)}, L={len(losers)}) -> Selected {count} pairs.")

    print("=" * 40)
    print(f"Total Strict Pairs: {len(pairs)}")
    print(f"Covered Length Bins: {total_bins_processed}")
    print("=" * 40)

    random.shuffle(pairs)

    with open(output_json, 'w') as f:
        json.dump(pairs, f, indent=2)


if __name__ == "__main__":
    build_structure_pairs()