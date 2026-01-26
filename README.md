# Decoupling Structure and Property in Discrete Protein Diffusion: Alignment Dynamics and Collapse Mechanisms

**Official implementation for KDD 2026 (AI for Sciences Track) submission.**

[![Teaser](assets/main_diagram.png)](assets/main_diagram.pdf)

> **main_diagram**: **(A) Minimalist Alignment Protocol.** We employ a streamlined discrete diffusion pipeline with offline DPO and deterministic oracles. **(B) Dynamics Decoupling.** Our trajectory analysis reveals that structural restoration (Fast) and property optimization (Slow) operate on distinct timescales.

## Abstract
Direct Preference Optimization (DPO) has emerged as a powerful paradigm for aligning generative models. In this work, we challenge the assumption that structural and functional alignments must be coupled. We uncover a fundamental **"Dynamics Decoupling"** phenomenon: discrete diffusion models possess intrinsic structural robustness, enabling a minimalist alignment strategy. However, over-optimization leads to a "Goodhart Collapse" driven by chemical exploitation (e.g., Poly-Arginine accumulation).

## Repository Structure

```text
.
├── assets/             # Paper figures and diagrams
├── data/               # Datasets and experimental logs
│   ├── processed/      # Cleaned JSON/CSV for DPO & visualization
│   └── raw/            # Original source data
├── src/                # Core source code
│   ├── models/         # Discrete DiT architecture
│   └── training/       # DPO trainer implementation
├── visualization/      # Scripts to reproduce paper figures (Fig 2-5)
├── sampling/           # Inference and sampling scripts
└── requirements.txt    # Python dependencies
