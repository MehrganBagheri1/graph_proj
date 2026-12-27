# Machine Learning and Graph Neural Networks Predict Graph Properties: Chromatic Number, Triangle Count, and Clustering Coefficient

Official implementation and experimental suite for the paper:

> **Machine learning and graph neural networks predict graph properties: Chromatic number, triangle count, and clustering coefficient**  
> **Mehdi Alaeiyan\***, **Kimia Bayat**, **Mehrgan Bagheri**  
> *School of Mathematics, Iran University of Science and Technology, Narmak, Tehran 16846, Iran*

---

## Overview

Exact computation of structural graph invariants—particularly the **chromatic number** $\chi(G)$ (NP-hard), **number of triangles** $T(G) = \frac{1}{6}\operatorname{tr}(A^3)$, and **average clustering coefficient** $C(G)$—becomes computationally expensive as graph size grows.

This repository provides a reproducible dual-paradigm framework comparing:
1. **Adjacency-Matrix Tabular Machine Learning** (9 classical classifiers & 7 regressors over 14 matrix descriptors, plus invariant 11-feature and compact 6-feature subsets), and
2. **End-to-End Graph Neural Networks (GNNs)** (Multi-Task GIN, GIN+Degree, GCN, GraphSAGE, GAT, PNA, Regression-Only Multi-Task GIN, and Single-Task GIN).

Both benchmarks reported in the paper run on the **same unified dataset**:
- **Primary Benchmark (`primary_benchmark/`, Section 4):** $91{,}585$ deduplicated random graph instances ($|V| \in [4, 50]$, `seed=42`, $\tau \sim \mathcal{U}(0.1, 0.9)$) labeled via exact bitmask DSATUR branch-and-bound, exact matrix trace cubed, and exact local clustering coefficient.
- **Diagnostic & Robustness Suite (`diagnostic_suite/`, Section 5):** Conducted on the same $91{,}585$-graph benchmark ($73{,}268$ train / $18{,}317$ test), covering feature multicollinearity (VIF), leave-group-out ablation, Permutation Importance & TreeSHAP (for HistGradientBoosting), vertex permutation invariance ($PAP^T$), Weisfeiler–Lehman (WL) isomorphism-aware splitting (0% leakage), 6-architecture GNN comparisons, Multi-Task vs. Single-Task ablations, imbalanced minority-class diagnostics, size/density stratified error analysis, size extrapolation ($[4,30] \to [31,50]$), zero-shot real-world unweighted graphs, 5-seed statistical validation, and computational break-even analysis.

---

## Repository Structure

```text
.
├── primary_benchmark/                  # Section 4: Primary 91,585-graph benchmark
│   ├── dataset_generation.py           # Algorithm 1 + exact DSATUR/trace/clustering + 17-tuple dedup
│   ├── results_logger.py               # Excel result logger for primary benchmark
│   ├── tabular_ml.py                   # 9 tabular classifiers + 7 regressors (Tables 3–7)
│   ├── gnn_model.py                    # Primary Multi-Task GIN (150 epochs, Tables 3–7 & Fig. 3)
│   └── visualizations_and_analysis.py  # Dataset distribution, RF scatter plots, and runtime curves
│
├── diagnostic_suite/                   # Section 5: 91,585-graph diagnostic analyses (31 sheets)
│   ├── revision_logger.py              # Environment & multi-sheet Excel/CSV logger
│   ├── exp1_feature_and_leakage_analysis.py  # VIF, ablation, Perm. Imp., SHAP, PAP^T, WL split
│   ├── exp2_tabular_extended.py        # Imbalance metrics, stratified errors, OOD, 5-seed, break-even
│   └── exp3_gnn_comprehensive.py       # 6 GNN architectures, MT ablation, WL split, 5-seed GIN, OOD
│
├── figures/                            # Publication figures referenced in the manuscript
│   ├── fig_block_diagram.png
│   ├── Fig_Sample_Distribution.png
│   ├── Fig7_GNN_Loss_Curve.png
│   ├── Fig4_Scatter_RF_Chrom.png
│   ├── Fig5_Scatter_RF_Triangles.png
│   ├── Fig6_Scatter_RF_Clustering.png
│   ├── Fig_Rev1_Corr_Heatmap.png
│   ├── Fig_Rev2_Perm_Importance.png
│   ├── Fig_Rev3_Stratified_Error.png
│   └── Fig_Time_Improvement.png
│
├── results/                            # Consolidated Excel summaries
│   ├── Evaluation_Results_Summary.xlsx # Primary 91,585-graph benchmark results (Section 4)
│   └── Revision_Results_Summary.xlsx   # Full 91,585-graph diagnostic suite (31 sheets, Section 5)
│
├── revision_results/                   # Individual CSV outputs for all 31 diagnostic sheets
├── requirements.txt                    # Python dependencies
├── .gitignore                          # Excludes generated datasets, caches, checkpoints, and build files
└── README.md
```

---

## Installation

The diagnostic suite was executed on **Windows 11 (AMD64)**, **Intel 16-core CPU**, **NVIDIA GeForce RTX 3060 Laptop GPU (CUDA 12.4)**, **Python 3.12.3**, `torch 2.6.0+cu124`, `torch_geometric 2.8.1`, `scikit-learn 1.9.1`, `networkx 3.7`, and `shap 0.54.1`.

```bash
# 1. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate.bat     # Windows

# 2. Install dependencies
pip install -r requirements.txt
```

> **Note on PyTorch & PyTorch Geometric:** For CUDA-enabled GPUs, install the matching `torch` and `torch-geometric` wheels from [PyTorch](https://www.google.com/search?q=https%3A%2F%2Fpytorch.org%2Fget-started%2Flocally%2F) and [PyG](https://www.google.com/search?q=https%3A%2F%2Fpytorch-geometric.readthedocs.io%2Fen%2Flatest%2Finstall%2Finstallation.html) before running `pip install -r requirements.txt`.

---

## Reproducing the Experiments

> **Important:** Run all scripts **from the repository root directory** so generated dataset files (`graph_properties_dataset.csv`, `unified_graphs.pt`, `runtime_benchmark.csv`) are shared cleanly across both suites.

### 1. Primary Benchmark ($N = 91{,}585$, Section 4)

```bash
# Step 1: Generate 100,000 random graphs (seed=42), compute exact invariants,
# and deduplicate on the rounded 17-tuple (14 features + 3 targets) -> 91,585 instances
python primary_benchmark/dataset_generation.py

# Step 2: Train and evaluate classical Tabular ML models (Tables 3–7)
python primary_benchmark/tabular_ml.py

# Step 3: Train and evaluate the primary Multi-Task GIN (150 epochs, Tables 3–7 & Fig. 3)
python primary_benchmark/gnn_model.py

# Step 4: Generate dataset distribution, RF scatter, and runtime figures
python primary_benchmark/visualizations_and_analysis.py
```

### 2. Diagnostic & Robustness Suite ($N = 91{,}585$, Section 5)

Run the three diagnostic scripts sequentially from the repository root (`exp2` imports helpers from `exp1`, and `exp3` imports helpers from `exp2`; controlled GNN comparisons use up to `80` epochs with early stopping):

```bash
# Experiment 1: Correlation/VIF, subset & group ablation, Permutation Importance,
# TreeSHAP (HistGradientBoosting), vertex permutation invariance (PAP^T), and WL leakage audit
python diagnostic_suite/exp1_feature_and_leakage_analysis.py

# Experiment 2: Imbalanced classification (Balanced Acc, MCC, PR-AUC, class weighting),
# size/density stratified errors, size extrapolation, real-world graphs, 5-seed stats, break-even
python diagnostic_suite/exp2_tabular_extended.py

# Experiment 3: 6-architecture GNN benchmark (GIN, GIN+Degree, GCN, GraphSAGE, GAT, PNA),
# Multi-Task vs. Reg-Only vs. Single-Task ablation, WL split GNN, 5-seed GIN, OOD GNN
python diagnostic_suite/exp3_gnn_comprehensive.py
```

All 31 diagnostic outputs are saved as CSV files under `revision_results/` and logged to `Revision_Results_Summary.xlsx`.

---

## Key Empirical Findings

### Primary Benchmark ($N = 91{,}585$; 80/20 Split, `random_state=42`)

| Task | Leading Model | Key Metric | Runner-Up / Notes |
| :--- | :--- | :--- | :--- |
| Binary $\chi(G) > 2$ | **GIN Multi-Task** | Acc `99.45%`, MCC `0.8319` | HistGradientBoosting `99.30%` ($\approx 27$ graphs diff. on $18{,}317$ test) |
| Binary $T(G) > 0$ | **GIN Multi-Task** | Acc `99.15%`, MCC `0.7845` | Linear SVM `98.86%`, MCC `0.7084` |
| Regression $\chi(G)$ | **MLP (Tabular)** | $r = 0.9942$, RMSE `0.4196` | HistGradientBoosting RMSE `0.4246` |
| Regression $T(G)$ | **Random Forest** | $r = 1.0000$, RMSE `14.1346` | MLP RMSE `20.2091`; GIN RMSE `90.0963` |
| Regression $C(G)$ | **GIN Multi-Task / HGB** | GIN `0.0387` vs. HGB `0.0395` | Comparable ($0.0008$ gap); GIN leads 5-seed (`0.0382 ± 0.0007` vs. `0.0393 ± 0.0007`) |

### Diagnostic Suite Highlights ($N = 91{,}585$, RTX 3060 GPU)

- **Strict Permutation Invariance:** Dropping the 3 vertex-order-sensitive bandwidth descriptors (`lowband`, `upband`, `maxband`) yields an **11-feature invariant subset** with exact `0.00000` relabeling drift and no accuracy degradation ($\chi$ RMSE `0.4246 -> 0.4251`, within 5-seed std $\pm 0.0025$; $C$ RMSE `0.0395 -> 0.0393`). The compact 6-feature subset is `{n, avg_nnz, nc, S, max_S, min_S}`.
- **Zero-Leakage WL Splitting:** Across $91{,}585$ graphs ($90{,}255$ unique WL classes), enforcing `GroupShuffleSplit` eliminates the `1.98%` (`363 / 18,317`) train–test WL overlap while preserving $\chi(G)$ and $T(G)$ accuracy, with only a modest `2.5–4.4%` increase in clustering RMSE (HGB: `0.0395 -> 0.0405`; GIN: `0.0383 -> 0.0400`).
- **GNN Expressiveness & Conditioning:** Augmenting GIN with explicit vertex degrees (`GIN + Degree`, +128 params) cuts triangle RMSE by **$4.2\times$** (`128.54 -> 30.51`) and lowers chromatic RMSE (`0.5297 -> 0.4227`), while **PNA** achieves the best GNN clustering RMSE (`0.0334`) and minority-class classification ($\chi > 2$: Balanced Acc `93.77%`, MCC `0.9117`, Minority F1 `0.9124`).
- **Multi-Task Trade-Off (single-seed, 80 epochs):** Multi-Task GIN outperforms single-task GINs across all three regression targets ($\chi$: `0.5297` vs. `0.8164`; $T$: `128.54` vs. `150.63`; $C$: `0.0383` vs. `0.0411`) in `307.8 s` vs. `501.3 s` for the three single-task regressors alone; Regression-Only Multi-Task attains the lowest triangle RMSE (`111.64` in `111.3 s`).
- **Computational Speedup & Break-Even:** At $|V| = 50$, exact computation of all three properties averages `192.30 ms` (`186.17 ms` DSATUR coloring + `0.32 ms` triangles + `5.80 ms` clustering). Learned surrogates deliver `1,215–1,230×` (tabular CPU) and `2,993–5,348×` (batched GNN GPU averaged over $|V|\in[4,50]$) speedups, breaking even on full offline labeling + training cost after `9,223–12,822` queries.

---

## Citation

If you use this codebase or benchmark in your research, please cite:

```bibtex
@article{alaeiyan2026graphproperties,
  title   = {Machine learning and graph neural networks predict graph properties: Chromatic number, triangle count, and clustering coefficient},
  author  = {Alaeiyan, Mehdi and Bayat, Kimia and Bagheri, Mehrgan},
  journal = {Manuscript},
  year    = {2026}
}
```

---

## Contact

For questions regarding the paper or codebase, please contact the authors:
- **Mehdi Alaeiyan\*** — `alaeiyan@iust.ac.ir`
- **Kimia Bayat** — `bayat_k1381@arch.iust.ac.ir`
- **Mehrgan Bagheri** — `mehrgan_bagheri@mathdep.iust.ac.ir`
