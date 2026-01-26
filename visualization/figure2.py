import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

struct_epochs = np.array([0, 1, 2, 3, 4, 5, 10, 50, 100])
struct_plddt  = np.array([76.50, 80.87, 81.75, 82.41, 82.08, 81.82, 80.46, 77.99, 65.35])
struct_plddt_std = np.array([15.86, 8.20, 4.87, 3.21, 3.31, 3.45, 3.95, 7.62, 15.81])

sol_epochs = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
sol_plddt  = np.array([76.56, 80.39, 80.29, 80.32, 80.28, 80.31, 77.50, 68.67, 64.80, 39.95, 33.35])
sol_plddt_std = np.array([15.50, 6.87, 6.61, 5.43, 5.42, 4.16, 9.86, 20.43, 20.25, 14.78, 6.21])
sol_gravy  = np.array([-0.328, -0.479, -0.533, -0.565, -0.594, -0.620, -0.704, -0.755, -0.876, -1.161, -1.170])
sol_gravy_std = np.array([0.152, 0.133, 0.137, 0.148, 0.165, 0.177, 0.294, 0.331, 0.325, 0.281, 0.264])

sns.set_theme(style="ticks")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams.update({
    'font.size': 11,
    'axes.linewidth': 1.2,
    'xtick.major.width': 1.2,
    'ytick.major.width': 1.2,
})

C_ANCHOR   = '#1F77B4'   # Steel Blue
C_WARNING  = '#C62828'   # Dark Red
C_CONTROL  = '#FF7F0E'   # Deep Orange
C_PARETO   = '#555555'   # Dark Grey

fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14, 6))

# ================= Early Dynamics (Zoom In) =================
# Structure-DPO (Baseline)
ax_left.plot(struct_epochs, struct_plddt, color=C_ANCHOR, lw=2.5, marker='o', markersize=5, label='Structure-DPO (Baseline)')
ax_left.fill_between(struct_epochs, struct_plddt - struct_plddt_std, struct_plddt + struct_plddt_std, color=C_ANCHOR, alpha=0.1, ec='none')

# Solubility-DPO (Main)
ax_left.plot(sol_epochs, sol_plddt, color=C_WARNING, lw=2.5, ls='--', marker='s', markersize=5, label='Solubility-DPO (Main)')
ax_left.fill_between(sol_epochs, sol_plddt - sol_plddt_std, sol_plddt + sol_plddt_std, color=C_WARNING, alpha=0.1, ec='none')

ax_left.set_xlim(-1, 35)
ax_left.set_ylim(70, 90)
ax_left.set_title('(a) Early Phase: Decoupled Restoration', fontweight='bold', fontsize=12, pad=12)
ax_left.set_xlabel('Training Epochs', fontweight='bold')
ax_left.set_ylabel('Structure Confidence (pLDDT)', fontweight='bold')
ax_left.grid(True, linestyle=':', alpha=0.4)

bbox = dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.8)
ax_left.annotate('Instant Peak\n(Epoch 3)', xy=(3, 82.41), xytext=(8, 85.5),
                 arrowprops=dict(arrowstyle='->', color=C_ANCHOR, lw=1.5),
                 color=C_ANCHOR, fontweight='bold', bbox=bbox)

ax_left.annotate('Delayed Peak\n(Epoch 30)', xy=(30, 80.32), xytext=(17, 76),
                 arrowprops=dict(arrowstyle='->', color=C_WARNING, lw=1.5, ls='--'),
                 color=C_WARNING, fontweight='bold', bbox=bbox)

ax_left.legend(loc='lower right', frameon=True, fontsize=10)


# ================= Long-term Evolution (Full View) =================
ax_r1 = ax_right
ax_r2 = ax_right.twinx()

# Structure-DPO (Baseline)
ax_r1.plot(struct_epochs, struct_plddt, color=C_ANCHOR, lw=1.5, alpha=0.4, label='Structure-DPO (Ref)')

# Solubility-DPO (Structure)
ax_r1.plot(sol_epochs, sol_plddt, color=C_WARNING, lw=2.5, ls='--', label='Solubility-DPO Structure')
ax_r1.fill_between(sol_epochs, sol_plddt - sol_plddt_std, sol_plddt + sol_plddt_std, color=C_WARNING, alpha=0.08, ec='none')

# Solubility-DPO (Property)
ax_r2.plot(sol_epochs, sol_gravy, color=C_CONTROL, lw=2.5, label='Solubility-DPO GRAVY')
ax_r2.fill_between(sol_epochs, sol_gravy - sol_gravy_std, sol_gravy + sol_gravy_std, color=C_CONTROL, alpha=0.08, ec='none')

ax_r1.set_xlim(0, 105)
ax_r1.set_ylim(25, 95)
ax_r2.set_ylim(0, -1.5)
ax_r2.invert_yaxis()

ax_r1.set_title('(b) Late Phase: Structural Collapse', fontweight='bold', fontsize=12, pad=12)
ax_r1.set_xlabel('Training Epochs', fontweight='bold')
ax_r2.set_ylabel('Hydrophobicity (GRAVY)', fontweight='bold', color=C_CONTROL, rotation=270, labelpad=15)

ax_r2.spines['right'].set_color(C_CONTROL)
ax_r2.spines['right'].set_linewidth(1.5)
ax_r2.tick_params(axis='y', colors=C_CONTROL)

ax_r1.axvline(50, color=C_PARETO, ls=':', lw=2)
ax_r1.text(50, 30, 'Pareto Frontier\n(Epoch 50)', color=C_PARETO, ha='center', va='bottom', fontsize=9, fontweight='bold', bbox=bbox)

ax_r1.annotate('Collapse', xy=(90, 40), xytext=(60, 35),
               arrowprops=dict(arrowstyle='->', color=C_WARNING, lw=1.5),
               color=C_WARNING, fontweight='bold', bbox=bbox)

lines_1, labels_1 = ax_r1.get_legend_handles_labels()
lines_2, labels_2 = ax_r2.get_legend_handles_labels()
ax_r1.legend(lines_1 + lines_2, [l for l in labels_1] + [l for l in labels_2], loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False)

plt.tight_layout()
plt.savefig('Dual_Phase_Dynamics.pdf', dpi=300)
plt.savefig('Dual_Phase_Dynamics.png', dpi=300)