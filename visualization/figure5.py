import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path
import os


project_root = Path(__file__).resolve().parent.parent
result_dir = project_root / "data/processed"

file_sync = result_dir / "results_sync.json"
file_indep = result_dir / "results_indep.json"

output_file = "ablation_final_evidence.pdf"


def load_data(filename):
    if not os.path.exists(filename):
        return None
    with open(filename, 'r') as f:
        return json.load(f)


def main():
    data_sync = load_data(file_sync)
    data_indep = load_data(file_indep)

    if not data_sync or not data_indep:
        return

    loss_sync = np.array(data_sync['dpo_loss'])
    grad_sync = np.array(data_sync['grad_norm'])

    loss_indep = np.array(data_indep['dpo_loss'])
    grad_indep = np.array(data_indep['grad_norm'])

    min_len = min(len(loss_sync), len(loss_indep))
    loss_sync, grad_sync = loss_sync[:min_len], grad_sync[:min_len]
    loss_indep, grad_indep = loss_indep[:min_len], grad_indep[:min_len]

    grad_var_sync = np.var(grad_sync)
    grad_var_indep = np.var(grad_indep)
    reduction = (grad_var_indep - grad_var_sync) / grad_var_indep * 100

    print(f"Variance Reduction: {reduction:.2f}%")


    fig = plt.figure(figsize=(14, 6))

    ax1 = fig.add_subplot(1, 2, 1)

    ax1.plot(loss_indep, color='#ffadad', alpha=0.3, linewidth=0.5)
    ax1.plot(pd.Series(loss_indep).rolling(50).mean(), color='#d62828', linewidth=2, label='Independent Masking')

    ax1.plot(loss_sync, color='#a0c4ff', alpha=0.3, linewidth=0.5)
    ax1.plot(pd.Series(loss_sync).rolling(50).mean(), color='#0077b6', linewidth=2, label='Synchronized Masking')

    ax1.set_title("Training Loss Stability", fontweight='bold', fontsize=14)
    ax1.set_xlabel("Training Steps", fontsize=12)
    ax1.set_ylabel("DPO Loss", fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3, linestyle='--')

    ax2 = fig.add_subplot(1, 2, 2)

    df_grad = pd.DataFrame({
        'Gradient Norm': np.concatenate([grad_indep, grad_sync]),
        'Method': ['Independent Masking'] * len(grad_indep) + ['Synchronized Masking'] * len(grad_sync)
    })

    sns.violinplot(data=df_grad, x='Method', y='Gradient Norm', ax=ax2, palette=['#ffadad', '#a0c4ff'],
                   inner="quartile", linewidth=1.5)

    y_max = df_grad['Gradient Norm'].max()
    ax2.text(0.5, y_max * 0.9, f"Variance Reduced by\n{reduction:.1f}%",
             ha='center', va='center',
             bbox=dict(facecolor='white', alpha=0.9, edgecolor='green', boxstyle='round,pad=0.5'),
             color='green', fontweight='bold', fontsize=12)

    ax2.set_title("Gradient Norm Distribution", fontweight='bold', fontsize=14)
    ax2.set_xlabel("Method", fontsize=12)
    ax2.set_ylabel("Gradient Norm", fontsize=12)
    ax2.grid(True, alpha=0.3, axis='y', linestyle='--')

    plt.tight_layout()

    plt.savefig(output_file, format='pdf', bbox_inches='tight')

if __name__ == "__main__":
    main()