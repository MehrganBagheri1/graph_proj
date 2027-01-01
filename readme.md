# Predicting Chromatic Number, Triangle Count, and Clustering Coefficient with Machine Learning and GNNs

Code and results for the paper **"Machine learning and graph neural networks predict graph properties: Chromatic number, triangle count, and clustering coefficient"** by Mehdi Alaeiyan, Kimia Bayat, and Mehrgan Bagheri (School of Mathematics, Iran University of Science and Technology).

The project compares two ways of predicting the chromatic number χ(G), the number of triangles T(G), and the average clustering coefficient C(G):

- **Tabular models** trained on 14 features of the adjacency matrix.
- **Graph neural networks** trained directly on the edge list (GIN, GIN with degree features, GCN, GraphSAGE, GAT, PNA).

The benchmark has 91,585 deduplicated random graphs with 4 to 50 vertices and exact labels.

## Repository layout

```text
run_all.py                      runs the whole pipeline in order
primary_benchmark/
  dataset_generation.py         random graphs, exact labels, deduplication
  tabular_ml.py                 tabular classifiers and regressors (Tables 3-7)
  gnn_model.py                  primary multi-task GIN (Tables 3-7, loss curve)
  visualizations_and_analysis.py  distribution, scatter, and timing figures
  results_logger.py
diagnostic_suite/
  exp1_feature_and_leakage_analysis.py  VIF, ablation, importance, SHAP, relabeling, WL split
  exp2_tabular_extended.py      imbalance, stratified errors, extrapolation, real graphs, five seeds
  exp3_gnn_comprehensive.py     GNN architectures, multi-task ablation, GNN diagnostics
  timing_benchmark.py           timings and break-even counts
  revision_logger.py
figures/                        figures
revision_results/               one CSV per diagnostic table
Evaluation_Results_Summary.xlsx   primary results
Revision_Results_Summary.xlsx     diagnostic results
dataset_summary.csv             dataset counts and labeling time
timing_by_n.csv                 time per graph for each graph size
requirements.txt
```

## Installation

The reported results were obtained with Python 3.12.3 on Windows 11, an RTX 3060 Laptop GPU, and CUDA 12.4.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # Linux / macOS

pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

## Running

Run all commands from the repository root.

```bash
python run_all.py --smoke   # checks that every step runs; the numbers are meaningless
python run_all.py           # full run
```

Both commands first move the outputs of earlier runs to `old_outputs/<time>/`. A smoke run writes its figures to `figures_smoke/`.

The full run is long: the GNN experiments alone train dozens of models and took more than ten hours on the machine above.

To run steps one at a time, use this order:

```bash
python primary_benchmark/dataset_generation.py
python primary_benchmark/tabular_ml.py
python primary_benchmark/gnn_model.py
python diagnostic_suite/exp1_feature_and_leakage_analysis.py
python diagnostic_suite/exp2_tabular_extended.py
python diagnostic_suite/exp3_gnn_comprehensive.py
python diagnostic_suite/timing_benchmark.py
python primary_benchmark/visualizations_and_analysis.py
```

Do not run other heavy programs during `timing_benchmark.py`. The generated dataset (`graph_properties_dataset.csv`, `unified_graphs.pt`) and model checkpoints are not stored in the repository.

## Reproducibility

Graph `i` is generated with seed `42 + i`, and graphs are processed in a fixed order, so the dataset and data splits are the same on every run. GNN training uses PyTorch's deterministic mode where available, but some GPU operations may still differ slightly between runs. Timings depend on the machine and its load.

## GNN training protocol

Adam (learning rate 0.005), batch size 128, at most 150 epochs, learning-rate halving on a validation plateau (patience 8), early stopping (patience 15), and 10% of the training set for validation.

## Main results

Primary benchmark, 80/20 split (`random_state=42`, 18,317 test graphs):

| Task | Best model | Result | Next |
|---|---|---|---|
| χ > 2 | Multi-task GIN | accuracy 99.36%, MCC 0.811 | Linear SVM 99.26%, MCC 0.780 |
| T > 0 | Multi-task GIN | accuracy 99.14%, MCC 0.806 | Linear SVM 98.80%, MCC 0.716 |
| χ (RMSE) | MLP | 0.4201 | HistGradientBoosting 0.4262 |
| T (RMSE) | Random Forest | 14.10 | Decision Tree 18.39 |
| C (RMSE) | Multi-task GIN | 0.0381 | MLP 0.0395 |

Diagnostics:

- Dropping the three bandwidth features gives an 11-feature model that is invariant to vertex relabeling, with practically the same accuracy.
- A Weisfeiler-Lehman group split removes the 2.11% train-test overlap with little effect on performance.
- Adding node degrees lowers the GIN triangle RMSE from 86.17 to 38.98. PNA has the best GNN clustering RMSE (0.0323).
- Over five seeds, multi-task training saves time but is not consistently more accurate than single-task training.
- At 50 vertices, batched inference is 319-883 times faster (tabular) and 473-596 times faster (GNN) than exact computation. For single queries the speedups are 6-167 and 19-45 times.
- Including exact labeling, the offline cost is recovered after about 23,000 to 62,000 queries, depending on the model.

## Limitations

The models are trained on random graphs only. They do not transfer reliably to structured real-world networks or to graphs larger than those seen in training.

## Contact

Mehdi Alaeiyan (corresponding author): `alaeiyan@iust.ac.ir`
Kimia Bayat: `bayat_k1381@arch.iust.ac.ir`
Mehrgan Bagheri: `mehrgan_bagheri@mathdep.iust.ac.ir`
