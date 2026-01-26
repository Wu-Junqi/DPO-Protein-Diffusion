import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis
import random
import json
from tqdm import tqdm

csv_path = "processed/dpo_candidates.csv"
output_solubility = "dpo_data_solubility.json"

NUM_PAIRS = 2000
SCORE_GAP_THRESHOLD = 0.15

# =========================================
def calculate_gravy(seq):
    try:
        clean_seq = seq.replace("X", "A").replace("B", "N").replace("Z", "Q")
        return ProteinAnalysis(clean_seq).gravy()
    except:
        return 999.0

df = pd.read_csv(csv_path)

valid_data = []

for idx, row in tqdm(df.iterrows(), total=len(df)):
    seq = row['sequence']
    if isinstance(seq, str) and len(seq) > 10:
        gravy = calculate_gravy(seq)
        if gravy != 999.0:
            valid_data.append({'seq': seq, 'score': gravy})

solubility_pairs = []

attempts = 0
while len(solubility_pairs) < NUM_PAIRS:
    attempts += 1
    if attempts > NUM_PAIRS * 20: break

    item_a, item_b = random.sample(valid_data, 2)
    score_a, score_b = item_a['score'], item_b['score']

    diff = abs(score_a - score_b)
    if diff < SCORE_GAP_THRESHOLD:
        continue

    if score_a < score_b:
        win, lose = item_a, item_b
    else:
        win, lose = item_b, item_a

    solubility_pairs.append({
        "prompt": "Generate a soluble protein.",
        "chosen": win['seq'],
        "rejected": lose['seq'],
        "score_diff": round(diff, 4)
    })

with open(output_solubility, "w") as f:
    json.dump(solubility_pairs, f, indent=4)

