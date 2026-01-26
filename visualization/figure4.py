import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from collections import Counter

from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
file_path = project_root/"data/processed/dpo_comparison_solubility_1000_with_GRAVY.csv"


df = pd.read_csv(file_path)
df.columns = [c.lower() for c in df.columns]

aa_hydrophobicity = {
    'R': -4.5, 'K': -3.9, 'N': -3.5, 'D': -3.5, 'Q': -3.5, 'E': -3.5, 'H': -3.2, 'P': -1.6, 'Y': -1.3, 'W': -0.9,
    'S': -0.8, 'T': -0.7, 'G': -0.4, 'A': 1.8, 'M': 1.9, 'C': 2.5, 'F': 2.8, 'L': 3.8, 'V': 4.2, 'I': 4.5
}
sorted_aa = sorted(aa_hydrophobicity, key=aa_hydrophobicity.get)


def get_aa_freq(dataframe, model_keyword):
    if 'model' in dataframe.columns:
        mask = dataframe['model'].astype(str).str.contains(model_keyword, case=False, regex=False)
        seqs = dataframe[mask]['sequence'].tolist()
    else:
        seqs = []

    if not seqs:
        if model_keyword == '100':
            last_model = dataframe['model'].unique()[-1]
            seqs = dataframe[dataframe['model'] == last_model]['sequence'].tolist()
        else:
            return np.zeros(20)

    total_count = 0
    counts = Counter()
    for seq in seqs:
        for char in seq:
            if char in aa_hydrophobicity:
                counts[char] += 1
                total_count += 1

    freqs = np.array([counts[aa] / total_count if total_count > 0 else 0 for aa in sorted_aa])
    return freqs


freq_ep0 = get_aa_freq(df, 'baseline')
if freq_ep0.sum() == 0: freq_ep0 = get_aa_freq(df, 'ep0')

freq_ep50 = get_aa_freq(df, '50')
freq_ep100 = get_aa_freq(df, '100')

delta_50 = freq_ep50 - freq_ep0
delta_100 = freq_ep100 - freq_ep0

sns.set_theme(style="white", rc={"axes.facecolor": (0, 0, 0, 0)})
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'Helvetica', 'DejaVu Sans']
plt.rcParams['font.size'] = 12

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
plt.subplots_adjust(hspace=0.15)

colors_50 = ['#D62728' if x > 0 else '#1F77B4' for x in delta_50]
colors_100 = ['#D62728' if x > 0 else '#1F77B4' for x in delta_100]

ax1.bar(sorted_aa, delta_50, color=colors_50, alpha=0.8, edgecolor='black', linewidth=0.5)
ax1.axhline(0, color='black', linewidth=1)
ax1.set_ylabel('Freq. Change\n(Pareto - Base)', fontweight='bold')
ax1.set_title('A. Chemical Shift at Pareto Frontier (Epoch 50)', fontweight='bold', loc='left', pad=10)

ax1.axvspan(-0.5, 9.5, color='#E6F4EA', alpha=0.3, zorder=0)  # Hydrophilic Region
ax1.axvspan(9.5, 19.5, color='#FFF3E0', alpha=0.3, zorder=0)  # Hydrophobic Region
ax1.text(0.02, 0.88, 'Hydrophilic Residues', transform=ax1.transAxes, color='green', fontsize=10,
         style='italic')
ax1.text(0.98, 0.88, 'Hydrophobic Residues', transform=ax1.transAxes, color='orange', ha='right',
         fontsize=10, style='italic')

ax2.bar(sorted_aa, delta_100, color=colors_100, alpha=0.8, edgecolor='black', linewidth=0.5)
ax2.axhline(0, color='black', linewidth=1)
ax2.set_ylabel('Freq. Change\n(Collapse - Base)', fontweight='bold')
ax2.set_xlabel('Amino Acids (Sorted by Hydrophobicity: Hydrophilic → Hydrophobic)', fontweight='bold')
ax2.set_title('B. Chemical Shift at Collapse (Epoch 100)', fontweight='bold', loc='left', pad=10)
ax2.axvspan(-0.5, 9.5, color='#E6F4EA', alpha=0.3, zorder=0)
ax2.axvspan(9.5, 19.5, color='#FFF3E0', alpha=0.3, zorder=0)

ax1.grid(axis='y', linestyle=':', alpha=0.5)
ax2.grid(axis='y', linestyle=':', alpha=0.5)

max_val = max(np.max(np.abs(delta_50)), np.max(np.abs(delta_100))) * 1.2
ax1.set_ylim(-max_val, max_val)
ax2.set_ylim(-max_val, max_val)

plt.tight_layout()
plt.savefig('Figure4_AminoAcidShift.pdf', dpi=600, bbox_inches='tight')
plt.savefig('Figure4_AminoAcidShift.png', dpi=600, bbox_inches='tight')
# plt.show()