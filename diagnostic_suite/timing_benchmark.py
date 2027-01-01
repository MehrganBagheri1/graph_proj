"""
Item 15: computational cost and break-even analysis.

Everything is measured here, in one process, on the same machine:
  * latency    = one graph per call (what a single query costs)
  * throughput = 256 graphs per call, divided by 256
Each surrogate predicts all three properties, so the comparison with the three exact
algorithms is like for like. Run it after dataset generation and exp3, with no other load.

Outputs: timing_by_n.csv (for the figure) and the sheet Item15_Timing_Cost.
"""

import os
import sys
import time

import networkx as nx
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from torch_geometric.data import Batch

from exp3_gnn_comprehensive import DEVICE, FlexibleGNN, build_pyg_dataset, compute_pna_degree_hist
from revision_logger import save_sheet

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "primary_benchmark"))
from dataset_generation import compute_targets, extract_features, generate_random_graph_adj

BATCH = 256
GRAPHS_PER_N = 30
GRAPHS_AT_50 = 200


def timed(function, repeats):
    function()  # warm-up call, not measured
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        function()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats


def fit_tabular(df):
    X = df.iloc[:, :14].values
    targets = df[["chromatic_number", "num_triangles", "clustering_coeff"]].values
    train, _ = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42)
    scaler = StandardScaler().fit(X[train])
    factories = {
        "HGB": lambda: HistGradientBoostingRegressor(random_state=42),
        "RF": lambda: RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "MLP": lambda: TransformedTargetRegressor(
            regressor=MLPRegressor(
                hidden_layer_sizes=(64, 32), max_iter=200, early_stopping=True, batch_size=256, random_state=42
            ),
            transformer=StandardScaler(),
        ),
    }
    models = {}
    for name, factory in factories.items():
        Xtr = scaler.transform(X[train]) if name == "MLP" else X[train]
        fitted, train_time = [], 0.0
        for k in range(3):
            model = factory()
            start = time.perf_counter()
            model.fit(Xtr, targets[train, k])
            train_time += time.perf_counter() - start
            if name == "RF":
                model.n_jobs = 1  # thread start-up dominates small predictions
            fitted.append(model)
        models[name] = (fitted, train_time, scaler if name == "MLP" else None)
    return models


def predict_all(entry, X):
    fitted, _, scaler = entry
    if scaler is not None:
        X = scaler.transform(X)
    return [model.predict(X) for model in fitted]


def main():
    # exp3 (imported above) switches on deterministic kernels, which distorts GPU timings
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = True
    df = pd.read_csv("graph_properties_dataset.csv")
    raw_graphs = torch.load("unified_graphs.pt", weights_only=True)
    tabular = fit_tabular(df)

    pna_deg = compute_pna_degree_hist(build_pyg_dataset(raw_graphs))
    gnns = {
        "GIN": (FlexibleGNN("GIN", 1).to(DEVICE).eval(), False),
        "GIN_Degree": (FlexibleGNN("GIN", 3).to(DEVICE).eval(), True),
        "PNA": (FlexibleGNN("PNA", 1, pna_deg=pna_deg).to(DEVICE).eval(), False),
    }

    rng = np.random.RandomState(12345)
    np.random.seed(12345)
    rows = []
    for n in range(4, 51):
        count = GRAPHS_AT_50 if n == 50 else GRAPHS_PER_N
        matrices = [generate_random_graph_adj(n, rng.uniform(0.1, 0.9)) for _ in range(count)]

        chrom, tri, clust, feat_time, features, items = [], [], [], [], [], []
        for A in matrices:
            start = time.perf_counter()
            f = extract_features(A)
            feat_time.append(time.perf_counter() - start)
            features.append(f)
            chi, triangles, clustering, t_chi, t_tri, t_cl = compute_targets(A)
            chrom.append(t_chi)
            tri.append(t_tri)
            clust.append(t_cl)
            items.append(
                {
                    "n": n,
                    "edge_index": torch.tensor(np.array(np.nonzero(A)), dtype=torch.long),
                    "chromatic_number": chi,
                    "num_triangles": triangles,
                    "clustering_coeff": clustering,
                }
            )

        row = {
            "n": n,
            "exact_chromatic_s": np.mean(chrom),
            "exact_triangles_s": np.mean(tri),
            "exact_clustering_s": np.mean(clust),
            "features_s": np.mean(feat_time),
        }

        X = np.array(features, dtype=float)
        X_batch = X[np.arange(BATCH) % len(X)]
        for name, entry in tabular.items():
            row[f"tabular_{name}_latency_s"] = row["features_s"] + timed(lambda: predict_all(entry, X[:1]), 10)
            row[f"tabular_{name}_throughput_s"] = (
                row["features_s"] + timed(lambda: predict_all(entry, X_batch), 5) / BATCH
            )

        for name, (model, use_degree) in gnns.items():
            def forward(indices):
                # Timed from the adjacency matrix, like the tabular feature extraction:
                # edge list, node features, batching and the forward pass.
                selected = [
                    {**items[i], "edge_index": torch.from_numpy(np.array(np.nonzero(matrices[i])))} for i in indices
                ]
                graphs = build_pyg_dataset(selected, use_degree_features=use_degree)
                batch = Batch.from_data_list(graphs).to(DEVICE)
                with torch.no_grad():
                    return model(batch.x, batch.edge_index, batch.batch).cpu()

            big = [i % len(items) for i in range(BATCH)]
            row[f"gnn_{name}_latency_s"] = timed(lambda: forward([0]), 20)
            row[f"gnn_{name}_throughput_s"] = timed(lambda: forward(big), 5) / BATCH
        rows.append(row)
        print(f"timed n={n}")

    timing = pd.DataFrame(rows)
    timing.to_csv("timing_by_n.csv", index=False)

    # ---- cost table and break-even at |V| = 50 ----
    summary = pd.read_csv("dataset_summary.csv").iloc[0]
    at50 = timing[timing["n"] == 50].iloc[0]
    exact50 = at50["exact_chromatic_s"] + at50["exact_triangles_s"] + at50["exact_clustering_s"]
    arch = pd.read_csv(os.path.join("revision_results", "Item10_GNN_Arch_Reg.csv"))

    def gnn_train_time(label):
        return float(arch.loc[arch["Architecture"] == label, "Train_s"].iloc[0])

    entries = [
        ("HistGradientBoosting", "tabular_HGB", tabular["HGB"][1], True),
        ("Random Forest", "tabular_RF", tabular["RF"][1], True),
        ("MLP", "tabular_MLP", tabular["MLP"][1], True),
        ("GIN Multi-Task", "gnn_GIN", gnn_train_time("GIN (Uniform x=1)"), False),
        ("GIN + Degree", "gnn_GIN_Degree", gnn_train_time("GIN + Degree Features"), False),
        ("PNA", "gnn_PNA", gnn_train_time("PNA (Uniform x=1)"), False),
    ]
    out = []
    for label, key, train_time, needs_features in entries:
        offline = summary["Label_Time_All_s"] + train_time
        if needs_features:
            offline += summary["Feature_Time_All_s"]
        for mode in ("latency", "throughput"):
            online = at50[f"{key}_{mode}_s"]
            saving = exact50 - online
            out.append(
                {
                    "Model": label,
                    "Mode": mode,
                    "Device": "cpu" if needs_features else DEVICE.type,
                    "Train_s": round(train_time, 2),
                    "Exact_ms_n50": round(exact50 * 1000, 3),
                    "Online_ms_n50": round(online * 1000, 5),
                    "Speedup_n50": round(exact50 / online, 1),
                    "Offline_Cost_s": round(offline, 2),
                    "BreakEven_TrainOnly": int(np.ceil(train_time / saving)) if saving > 0 else "never",
                    "BreakEven_Full": int(np.ceil(offline / saving)) if saving > 0 else "never",
                }
            )
    save_sheet(pd.DataFrame(out), "Item15_Timing_Cost")


if __name__ == "__main__":
    main()
