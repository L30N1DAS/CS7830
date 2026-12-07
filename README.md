# Inductive Biases and Structural Sensitivity of Knowledge Graph Embeddings on FB15k-237

**Author:** Anmol Saini  
**Course:** CS 7830 - Machine Learning

## Overview

This repository contains the code, experimental artifacts, and final report for a controlled empirical study evaluating Knowledge Graph Embedding (KGE) architectures on the **FB15k-237** link prediction benchmark. 

This project isolates architectural inductive biases under a unified optimization pipeline and introduces a **leakage-free stratified evaluation framework**. By partitioning held-out test triples along structural graph properties derived strictly from the training graph, we diagnose how different geometric spaces and scoring functions generalize—or degrade—across varying relational topologies and sparsity regimes.

For full mathematical formulations, theoretical hypotheses, and detailed error analyses, please refer to [`report.pdf`](./report.pdf).

---

## Experimental Design

### 1. Evaluated Model Families
All models are implemented in [PyKEEN](https://github.com/pykeen/pykeen) at a uniform latent dimensionality ($d = 128$) and trained under an identical Stochastic Local Closed World Assumption (`sLCWA`) loop using multi-class `CrossEntropyLoss` ($64$ negative samples per positive), the Adam optimizer ($\text{lr} = 10^{-3}$), and validation early stopping on filtered MRR:

* **TransE** — Translational distance in $\mathbb{R}^d$
* **DistMult** — Symmetric bilinear factorization in $\mathbb{R}^d$
* **ComplEx** — Asymmetric Hermitian bilinear factorization in $\mathbb{C}^d$
* **RotatE** — Relational phase rotation in $\mathbb{C}^d$
* **MuRE** — Multi-relational Euclidean distance with diagonal scaling and entity biases in $\mathbb{R}^d$

### 2. Stratified Diagnostic Slices
Without modifying or retraining the models, the $20{,}438$ transductively mapped test triples are evaluated across $12$ diagnostic subsets grouped into four structural families (computed strictly on `train.txt` to prevent test leakage):

1. **Relation Cardinality:** `1-to-1`, `1-to-N`, `N-to-1`, and `N-to-M` (Bordes et al. $1.5$ branching threshold on mean tails-per-head and heads-per-tail).
2. **Empirical Relation Symmetry:** `Symmetric` ($\text{overlap} \ge 0.50$) vs. `Antisymmetric` ($\text{overlap} \le 0.05$).
3. **Relation Frequency:** `Rare (<500)`, `Medium (500-3000)`, and `Frequent (>=3000)` training occurrences.
4. **Endpoint Entity Degree:** Quartile splits (`Low-Degree`, `Mid-Degree`, `High-Degree`) on the geometric mean training degree $\sqrt{\deg(h)\cdot\deg(t)}$.

---

## Key Results Summary

### Overall Filtered Test Baselines ($20{,}438$ Triples)

| Model | Overall MRR | Overall Hits@1 | Overall Hits@10 | Tail-Only MRR | Tail-Only Hits@10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TransE** | 0.3062 | 0.2150 | 0.4874 | 0.4078 | 0.6006 |
| **DistMult** | 0.2974 | 0.2102 | 0.4722 | 0.3907 | 0.5840 |
| **ComplEx** | 0.2759 | 0.1926 | 0.4441 | 0.3665 | 0.5578 |
| **RotatE** | **0.3234** | **0.2322** | **0.5070** | **0.4229** | **0.6161** |
| **MuRE** | 0.2751 | 0.1942 | 0.4340 | 0.3769 | 0.5580 |

### Core Takeaways
* **Best Aggregate Architecture:** **RotatE** achieves the strongest overall and tail-only metrics across the board, while **TransE** remains highly competitive and achieves the highest absolute MRR ($0.4883$) on `1-to-1` relations.
* **Norm Constraints vs. Unconstrained Overfitting:** Models with geometric norm constraints (unit-circle phase rotations in RotatE, unit $L_2$ entities in DistMult) exhibit steady convergence over $100+$ epochs, whereas unconstrained embeddings (ComplEx, MuRE) fit rapidly under cross-entropy loss and require early stopping ($10$–$20$ epochs) alongside variance-scaled initialization to prevent logit saturation.
* **Symmetric Self-Loop Penalty:** Across all models, symmetric relations exhibit a sharp drop in MRR ($-32.6\%$ to $-44.7\%$) alongside a simultaneous jump in Hits@10 ($+7.3\%$ to $+21.4\%$), driven by irreflexive self-queries $f(h, r, h)$ occupying Rank 1 during filtered evaluation.
* **Frequency–Cardinality Confounding:** Rare relations ($<500$ triples) substantially outperform frequent relations ($\ge 3000$ triples) because high relation frequency in FB15k-237 is heavily confounded with dense `N-to-M` candidate branching ($85.0\%$ `N-to-M` and mean $\text{HPT} = 298.86$ in frequent relations vs. $32.1\%$ and $26.91$ in rare relations).
* **Long-Tail Entity Sparsity:** Endpoint entity degree drives the widest performance swing across every model family, with MRR dropping $-30.1\%$ to $-44.8\%$ on low-degree entities and rising $+36.6\%$ to $+56.9\%$ on high-degree hubs.

---

## Repository Layout

```text
├── artifacts/
│   ├── model_complex/                     # Saved PyKEEN pipeline checkpoints & metadata for ComplEx
│   ├── model_distmult/                    # Saved PyKEEN pipeline checkpoints & metadata for DistMult
│   ├── model_mure/                        # Saved PyKEEN pipeline checkpoints & metadata for MuRE
│   ├── model_rotate/                      # Saved PyKEEN pipeline checkpoints & metadata for RotatE
│   ├── model_transe/                      # Saved PyKEEN pipeline checkpoints & metadata for TransE
│   ├── eda_distributions.png              # 2x2 plot of training graph structural distributions
│   ├── overall_baseline_results.csv       # Full-test-set filtered MRR and Hits@K metrics
│   ├── stratified_evaluation_results.csv  # Metrics & relative % changes across all 12 test slices
│   ├── stratified_mrr_sensitivity.png     # 2x2 bar chart of relative MRR % change by slice
│   ├── training_loss_curves.png           # Per-epoch sLCWA cross-entropy convergence trajectories
│   └── training_metadata.csv              # Device, parameter counts, epochs, and wall-clock runtimes
├── data/
│   ├── test.txt                           # FB15k-237 test triples (20,466 raw / 20,438 mapped)
│   ├── train.txt                          # FB15k-237 training triples (272,115 triples)
│   └── valid.txt                          # FB15k-237 validation triples (17,535 raw / 17,526 mapped)
├── .gitignore                             # Repository gitignore  
├── code.ipynb                             # Main Jupyter notebook (EDA, slicing, training, evaluation)
├── LICENSE                                # Repository license
├── README.md                              # Project documentation
├── report.pdf                             # Final IEEE-formatted report
└── requirements.txt                       # Python package dependencies for reproducibility
```

---

## Reproducibility Information

Experiments were executed locally on an Apple MacBook Pro (M4 Pro, 48 GB unified memory) utilizing PyTorch's Metal Performance Shaders (`mps`) backend with automatic CPU fallback enabled for unsupported complex operations (`PYTORCH_ENABLE_MPS_FALLBACK=1`). Total end-to-end training and evaluation across all five models completed in ~43 minutes on Apple Silicon (and also supports `cuda` or `cpu` automatically).

## License

This project is licensed under the terms specified in the [`LICENSE`](./LICENSE) file. Use of the included FB15k-237 dataset is subject to the license terms of its original release.