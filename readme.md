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

The codebase covers both benchmarks reported in the paper:
- **Primary Benchmark (`primary_benchmark/`, Section 4):** $91{,}585$ deduplicated random graph instances ($|V| \in [4, 50]$, `seed=42`, $\tau \sim \mathcal{U}(0.1, 0.9)$) labeled via exact bitmask DSATUR branch-and-bound, exact matrix trace cubed, and exact local clustering coefficient.
- **Diagnostic Suite (`diagnostic_suite/`, Section 5):** analyses on the same 91,585 graphs: feature collinearity (VIF), group ablation, permutation importance and SHAP, vertex permutation invariance, Weisfeiler–Lehman (WL) group splitting, six GNN configurations, multi-task ablation, class imbalance, stratified errors, size extrapolation, benchmark graphs, five-seed validation and break-even analysis.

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
├── diagnostic_suite/                   # Section 5: Diagnostic analyses on the 91,585 graphs
│   ├── revision_logger.py              # Environment & multi-sheet Excel logger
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
├── results/                            # Summary spreadsheets and final evaluation tables
│   ├── Evaluation_Results_Summary.xlsx # Primary 91,585-graph benchmark results (Section 4)
│   └── Revision_Results_Summary.xlsx   # 91,585-graph diagnostic suite results (Section 5)
│
├── requirements.txt                    # Python dependencies
├── .gitignore                          # Excludes generated datasets, checkpoints, and build artifacts
└── README.md
```

---

## Installation

Python 3.10+ is recommended (the paper's diagnostic suite was executed on Python 3.12.3 with PyTorch 2.6.0+cu124 and PyTorch Geometric 2.8.1).

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows

# 2. Install dependencies
pip install -r requirements.txt
```

> **Note on PyTorch & PyTorch Geometric:** If you are using a CUDA-enabled GPU, install the matching `torch` and `torch-geometric` wheels from the [PyTorch](https://www.google.com/search?q=https%3A%2F%2Fpytorch.org%2Fget-started%2Flocally%2F) and [PyG](https://www.google.com/search?q=https%3A%2F%2Fpytorch-geometric.readthedocs.io%2Fen%2Flatest%2Finstall%2Finstallation.html) installation guides before running `pip install -r requirements.txt`.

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

Run the three diagnostic scripts sequentially from the repository root (note that `exp2` imports helpers from `exp1`, and `exp3` imports helpers from `exp2`):

```bash
# Experiment 1: Correlation/VIF, subset & group ablation, Permutation Importance,
# TreeSHAP, vertex permutation invariance (PAP^T), and WL isomorphism leakage audit
python diagnostic_suite/exp1_feature_and_leakage_analysis.py

# Experiment 2: Imbalanced classification (Balanced Acc, MCC, PR-AUC, class weighting),
# size/density stratified errors, size extrapolation, real-world graphs, 5-seed stats, break-even
python diagnostic_suite/exp2_tabular_extended.py

# Experiment 3: 6-architecture GNN benchmark (GIN, GIN+Degree, GCN, GraphSAGE, GAT, PNA),
# Multi-Task vs. Reg-Only vs. Single-Task ablation, WL split GNN, 5-seed GIN, OOD GNN
python diagnostic_suite/exp3_gnn_comprehensive.py
```

All diagnostic outputs are automatically logged to `Revision_Results_Summary.xlsx`.

---

### Running everything

```bash
python run_all.py --smoke   # quick check that all steps run (numbers are meaningless)
python run_all.py           # full run; older outputs are moved to old_outputs/
```

The findings and the files in `results/` and `revision_results/` below come from the earlier
version of the code and must be regenerated with `run_all.py`.

---

## Key Empirical Findings

### Primary Benchmark ($N = 91{,}585$; 80/20 Split, `random_state=42`)

| Task | Leading Model | Key Metric | Runner-Up / Notes |
| :--- | :--- | :--- | :--- |
| Binary $\chi(G) > 2$ | **GIN Multi-Task** | Acc `99.45%`, MCC `0.8319` | HistGradientBoosting `99.30%` ($\approx 27$ graphs diff. on $18{,}317$ test) |
| Binary $T(G) > 0$ | **GIN Multi-Task** | Acc `99.15%`, MCC `0.7845` | Linear SVM `98.86%`, MCC `0.7084` |
| Regression $\chi(G)$ | **MLP (Tabular)** | $r = 0.9942$, RMSE `0.4196` | HistGradientBoosting RMSE `0.4246` |
| Regression $T(G)$ | **Random Forest** | $r = 1.0000$, RMSE `14.1346` | MLP RMSE `20.2091`; GIN RMSE `90.0963` |
| Regression $C(G)$ | **GIN Multi-Task / HGB** | GIN `0.0387` vs. HGB `0.0395` | Five-seed: GIN `0.0382 ± 0.0007`, HGB `0.0393 ± 0.0007` |

### Diagnostic Suite Highlights ($N = 91{,}585$)

- **Permutation invariance:** dropping `lowband`, `upband` and `maxband` gives an 11-feature subset with no relabeling drift and practically unchanged accuracy ($\chi$ RMSE `0.4246 → 0.4251`).
- **WL group split:** removes the `1.98%` train–test WL overlap; clustering RMSE rises by `2.5%` (HGB) and `4.4%` (GIN).
- **GNN architectures:** node-degree features reduce GIN triangle RMSE from `128.54` to `30.51`. PNA has the best GNN clustering RMSE (`0.0334`) and minority-class results ($\chi > 2$: balanced accuracy `93.77%`, MCC `0.9117`, minority F1 `0.9124`).
- **Multi-task learning (single seed):** clustering RMSE `0.0383` vs. `0.0411` single-task; regression-only multi-task has the lowest triangle RMSE (`111.64`).
- **Speed and break-even:** at $|V| = 50$, joint prediction is about `1,215–5,348×` faster than exact computation (`192.30 ms/graph`); including colouring labels and training, break-even is about `9,200–12,800` queries. GNN timings are batched GPU averages over all test sizes; tabular training and inference times refer to the $\chi$ model.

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

For questions regarding the paper or codebase, please contact the corresponding author:
- **Mehdi Alaeiyan** — `alaeiyan@iust.ac.ir`
- **Kimia Bayat** — `bayat_k1381@arch.iust.ac.ir`
- **Mehrgan Bagheri** — `mehrgan_bagheri@mathdep.iust.ac.ir`
