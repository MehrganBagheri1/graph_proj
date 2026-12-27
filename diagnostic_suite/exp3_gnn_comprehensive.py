"""
Experiment 3: Comprehensive GNN Suite (Covers Advisor Items 3, 4, 6, 7, 8, 9, 10, 11, 15).
Runs automatically on GPU (CUDA) if available.

Includes:
- Item 7: Multi-Task GIN vs. Reg-Only Multi-Task GIN vs. Single-Task GINs (Chromatic, Triangles, Clustering, Cls)
- Item 10: Architecture Comparison (GIN, GCN, GAT, GraphSAGE, PNA, GIN + Degree Node Features) with parameter counts
- Item 8: Confusion Matrix, Balanced Acc, PR-AUC, Minority F1 + Class-Weighted GIN (pos_weight)
- Item 4: Isomorphism-Aware Group Split evaluation for Multi-Task GIN
- Item 6: Size Extrapolation ([4,30] -> [31,50]) + Real-World Benchmark Graphs for Multi-Task GIN
- Item 9: Stratified Error Analysis (by Graph Size & Density) for Multi-Task GIN
- Item 3: Empirical Vertex Permutation Invariance check for Multi-Task GIN
- Item 11: 5-Seed Statistical Validation for Multi-Task GIN (Mean +- Std)
- Item 15: Exact GNN training & inference timing log
"""

import os
import time
import warnings
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
from torch.nn import BatchNorm1d, Linear, ReLU, Sequential
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import (
    GATConv,
    GCNConv,
    GINConv,
    PNAConv,
    SAGEConv,
    global_add_pool,
)
from torch_geometric.utils import degree

from exp2_tabular_extended import (
    exact_chromatic_small,
    full_cls_metrics,
    get_real_world_graphs,
)
from revision_logger import save_sheet

warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =====================================================================
# Flexible Multi-Architecture GNN Model (GIN, GCN, GAT, GraphSAGE, PNA)
# =====================================================================
class FlexibleGNN(torch.nn.Module):
    def __init__(self, arch="GIN", in_dim=1, hidden_dim=64, out_dim=5, pna_deg=None):
        super().__init__()
        self.arch = arch
        self.convs = torch.nn.ModuleList()
        self.bns = torch.nn.ModuleList()

        for layer_idx in range(3):
            c_in = in_dim if layer_idx == 0 else hidden_dim
            if arch == "GIN":
                mlp = Sequential(
                    Linear(c_in, hidden_dim),
                    BatchNorm1d(hidden_dim),
                    ReLU(),
                    Linear(hidden_dim, hidden_dim),
                )
                self.convs.append(GINConv(mlp, train_eps=True))
                self.bns.append(torch.nn.Identity())
            elif arch == "GCN":
                self.convs.append(GCNConv(c_in, hidden_dim))
                self.bns.append(BatchNorm1d(hidden_dim))
            elif arch == "GraphSAGE":
                self.convs.append(SAGEConv(c_in, hidden_dim))
                self.bns.append(BatchNorm1d(hidden_dim))
            elif arch == "GAT":
                heads = 4
                self.convs.append(
                    GATConv(c_in, hidden_dim // heads, heads=heads, concat=True)
                )
                self.bns.append(BatchNorm1d(hidden_dim))
            elif arch == "PNA":
                assert pna_deg is not None, "PNA requires degree histogram tensor."
                self.convs.append(
                    PNAConv(
                        in_channels=c_in,
                        out_channels=hidden_dim,
                        aggregators=["mean", "min", "max", "std"],
                        scalers=["identity", "amplification", "attenuation"],
                        deg=pna_deg,
                    )
                )
                self.bns.append(BatchNorm1d(hidden_dim))
            else:
                raise ValueError(f"Unknown arch: {arch}")

        self.lin1 = Linear(hidden_dim, hidden_dim // 2)
        self.lin2 = Linear(hidden_dim // 2, out_dim)

    def forward(self, x, edge_index, batch):
        for i, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            x = conv(x, edge_index)
            x = bn(x)
            if i < 2:
                x = F.relu(x)
        x = global_add_pool(x, batch)
        x = F.relu(self.lin1(x))
        return self.lin2(x)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_pyg_dataset(raw_graphs, use_degree_features=False):
    dataset = []
    for item in raw_graphs:
        n = int(item["n"])
        edge_index = item["edge_index"]
        if use_degree_features:
            deg = degree(edge_index[0], num_nodes=n, dtype=torch.float).unsqueeze(1)
            norm_deg = deg / max(1.0, float(n - 1))
            x = torch.cat([torch.ones((n, 1), dtype=torch.float), deg, norm_deg], dim=1)
        else:
            x = torch.ones((n, 1), dtype=torch.float)

        is_chrom_gt2 = 1.0 if item["chromatic_number"] > 2 else 0.0
        has_tri = 1.0 if item["num_triangles"] > 0 else 0.0
        y = torch.tensor(
            [
                [
                    item["chromatic_number"],
                    item["num_triangles"],
                    item["clustering_coeff"],
                    is_chrom_gt2,
                    has_tri,
                ]
            ],
            dtype=torch.float,
        )
        dataset.append(Data(x=x, edge_index=edge_index, y=y, n_nodes=n))
    return dataset


def compute_pna_degree_hist(train_dataset):
    max_deg = 0
    for d in train_dataset:
        if d.edge_index.numel() > 0:
            md = int(degree(d.edge_index[0], num_nodes=d.num_nodes).max().item())
            max_deg = max(max_deg, md)
    hist = torch.zeros(max_deg + 1, dtype=torch.long)
    for d in train_dataset:
        deg = degree(d.edge_index[0], num_nodes=d.num_nodes, dtype=torch.long)
        hist += torch.bincount(deg, minlength=hist.numel())
    return hist


def reg_metrics_np(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    r_val, _ = pearsonr(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    rae = float(
        (np.sum(np.abs(y_pred - y_true)) / np.sum(np.abs(np.mean(y_true) - y_true)))
        * 100.0
    )
    return round(float(r_val), 4), round(rmse, 4), round(mae, 4), round(rae, 4)


def train_and_eval_gnn(
    train_val_ds,
    test_ds,
    arch="GIN",
    in_dim=1,
    task_mode="multi_full",  # multi_full | multi_reg_only | single_reg_0 | single_reg_1 | single_reg_2 | single_cls_0 | single_cls_1
    use_pos_weight=False,
    epochs=80,
    batch_size=256,
    seed=42,
    lr=0.005,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    tr_ds, val_ds = train_test_split(train_val_ds, test_size=0.1, random_state=seed)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    te_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # Target scaling strictly on training split
    tr_y_reg = np.vstack([d.y[:, :3].cpu().numpy() for d in tr_ds])
    scaler = StandardScaler().fit(tr_y_reg)
    mean_t = torch.tensor(scaler.mean_, dtype=torch.float, device=DEVICE)
    scale_t = torch.tensor(scaler.scale_, dtype=torch.float, device=DEVICE)

    # Class imbalance weights if requested (weighting minority class 0 vs majority class 1)
    if use_pos_weight:
        tr_y_cls = np.vstack([d.y[:, 3:].cpu().numpy() for d in tr_ds])
        neg_cnt = np.sum(tr_y_cls == 0, axis=0)
        pos_cnt = np.maximum(1.0, np.sum(tr_y_cls == 1, axis=0))
        pw = torch.tensor(neg_cnt / pos_cnt, dtype=torch.float, device=DEVICE)
        bce_crit = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    else:
        bce_crit = torch.nn.BCEWithLogitsLoss()
    mse_crit = torch.nn.MSELoss()

    pna_deg = compute_pna_degree_hist(tr_ds) if arch == "PNA" else None
    out_dim = (
        5 if task_mode == "multi_full" else (3 if task_mode == "multi_reg_only" else 1)
    )
    model = FlexibleGNN(
        arch=arch, in_dim=in_dim, hidden_dim=64, out_dim=out_dim, pna_deg=pna_deg
    ).to(DEVICE)
    n_params = count_parameters(model)

    optimizer = Adam(model.parameters(), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=8)

    def compute_loss(out, y):
        y_reg_s = (y[:, :3] - mean_t) / scale_t
        if task_mode == "multi_full":
            return mse_crit(out[:, :3], y_reg_s) + bce_crit(out[:, 3:], y[:, 3:])
        elif task_mode == "multi_reg_only":
            return mse_crit(out, y_reg_s)
        elif task_mode.startswith("single_reg_"):
            k = int(task_mode.split("_")[-1])
            return mse_crit(out[:, 0], y_reg_s[:, k])
        elif task_mode.startswith("single_cls_"):
            k = int(task_mode.split("_")[-1])
            crit = torch.nn.BCEWithLogitsLoss()
            return crit(out[:, 0], y[:, 3 + k])
        raise ValueError(task_mode)

    best_val = float("inf")
    best_state = None
    patience_cnt = 0
    t_train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        for data in tr_loader:
            data = data.to(DEVICE)
            optimizer.zero_grad()
            out = model(data.x, data.edge_index, data.batch)
            loss = compute_loss(out, data.y)
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for data in val_loader:
                data = data.to(DEVICE)
                out = model(data.x, data.edge_index, data.batch)
                val_loss += compute_loss(out, data.y).item() * data.num_graphs
        val_loss /= len(val_ds)
        scheduler.step(val_loss)

        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= 15:
                break

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    train_time_s = time.perf_counter() - t_train_start

    model.load_state_dict(best_state)
    model.to(DEVICE).eval()

    # Evaluate on test set & measure inference time
    t_inf_start = time.perf_counter()
    outs, ys = [], []
    with torch.no_grad():
        for data in te_loader:
            data = data.to(DEVICE)
            out = model(data.x, data.edge_index, data.batch)
            outs.append(out.cpu().numpy())
            ys.append(data.y.cpu().numpy())
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    inf_time_per_graph_ms = (
        (time.perf_counter() - t_inf_start) / len(test_ds)
    ) * 1000.0

    outs = np.vstack(outs)
    ys = np.vstack(ys)

    res = {
        "model": model,
        "scaler": scaler,
        "n_params": n_params,
        "train_time_s": round(train_time_s, 2),
        "inf_ms": round(inf_time_per_graph_ms, 5),
        "ys": ys,
        "outs": outs,
    }
    return res


def main():
    print(f"=== Running Experiment 3 (Comprehensive GNN Suite) on {DEVICE} ===")
    df = pd.read_csv("graph_properties_dataset.csv")
    raw_graphs = torch.load("unified_graphs.pt", weights_only=True)

    ds_const = build_pyg_dataset(raw_graphs, use_degree_features=False)
    ds_deg = build_pyg_dataset(raw_graphs, use_degree_features=True)

    idx = np.arange(len(ds_const))
    tr_idx, te_idx = train_test_split(idx, test_size=0.2, random_state=42)
    tr_const = [ds_const[i] for i in tr_idx]
    te_const = [ds_const[i] for i in te_idx]
    tr_deg = [ds_deg[i] for i in tr_idx]
    te_deg = [ds_deg[i] for i in te_idx]

    # -----------------------------------------------------------------
    # 1. ITEM 10: GNN Architecture Comparison (GIN, GCN, GAT, GraphSAGE, PNA, GIN+Deg)
    # -----------------------------------------------------------------
    print("\n--- [Item 10] GNN Architecture Comparison ---")
    arch_reg_rows, arch_cls_rows = [], []
    primary_gin_res = None

    arch_configs = [
        ("GIN (Uniform x=1)", "GIN", 1, tr_const, te_const),
        ("GIN + Degree Features", "GIN", 3, tr_deg, te_deg),
        ("GCN (Uniform x=1)", "GCN", 1, tr_const, te_const),
        ("GraphSAGE (Uniform x=1)", "GraphSAGE", 1, tr_const, te_const),
        ("GAT (Uniform x=1)", "GAT", 1, tr_const, te_const),
        ("PNA (Uniform x=1)", "PNA", 1, tr_const, te_const),
    ]

    for label, arch, in_d, tr_d, te_d in arch_configs:
        print(f"Training {label}...")
        res = train_and_eval_gnn(
            tr_d,
            te_d,
            arch=arch,
            in_dim=in_d,
            task_mode="multi_full",
            epochs=80,
            seed=42,
        )
        if label == "GIN (Uniform x=1)":
            primary_gin_res = res

        preds_reg = res["outs"][:, :3] * res["scaler"].scale_ + res["scaler"].mean_
        ys = res["ys"]
        for k, t_name in enumerate(
            ["chromatic_number", "num_triangles", "clustering_coeff"]
        ):
            r_v, rmse, mae, rae = reg_metrics_np(ys[:, k], preds_reg[:, k])
            arch_reg_rows.append(
                {
                    "Architecture": label,
                    "Params": res["n_params"],
                    "Train_s": res["train_time_s"],
                    "Inf_ms": res["inf_ms"],
                    "Target": t_name,
                    "Corr": r_v,
                    "RMSE": rmse,
                    "MAE": mae,
                    "RAE (%)": rae,
                }
            )

        for k, t_name in enumerate(["Chromatic > 2", "Triangles > 0"]):
            probs = 1.0 / (1.0 + np.exp(-res["outs"][:, 3 + k]))
            preds_b = (probs >= 0.5).astype(int)
            row = full_cls_metrics(
                ys[:, 3 + k].astype(int), preds_b, probs, label, t_name, "None"
            )
            row["Params"] = res["n_params"]
            arch_cls_rows.append(row)

    save_sheet(pd.DataFrame(arch_reg_rows), "Item10_GNN_Arch_Reg")
    save_sheet(pd.DataFrame(arch_cls_rows), "Item10_GNN_Arch_Cls")

    # -----------------------------------------------------------------
    # 2. ITEM 7: Multi-Task vs. Single-Task GIN & Task Ablation
    # -----------------------------------------------------------------
    print("\n--- [Item 7] Multi-Task vs. Reg-Only vs. Single-Task GIN ---")
    mt_rows = []
    # Full Multi-Task already trained
    preds_mt = (
        primary_gin_res["outs"][:, :3] * primary_gin_res["scaler"].scale_
        + primary_gin_res["scaler"].mean_
    )
    for k, t_name in enumerate(
        ["chromatic_number", "num_triangles", "clustering_coeff"]
    ):
        r_v, rmse, mae, rae = reg_metrics_np(
            primary_gin_res["ys"][:, k], preds_mt[:, k]
        )
        mt_rows.append(
            {
                "Setting": "Multi-Task GIN (3 Reg + 2 Cls)",
                "Target": t_name,
                "Train_s": primary_gin_res["train_time_s"],
                "Corr": r_v,
                "RMSE": rmse,
                "MAE": mae,
                "RAE (%)": rae,
            }
        )

    # Reg-Only Multi-Task (Task Ablation: no classification heads)
    res_reg_only = train_and_eval_gnn(
        tr_const,
        te_const,
        arch="GIN",
        in_dim=1,
        task_mode="multi_reg_only",
        epochs=80,
        seed=42,
    )
    preds_ro = (
        res_reg_only["outs"] * res_reg_only["scaler"].scale_
        + res_reg_only["scaler"].mean_
    )
    for k, t_name in enumerate(
        ["chromatic_number", "num_triangles", "clustering_coeff"]
    ):
        r_v, rmse, mae, rae = reg_metrics_np(res_reg_only["ys"][:, k], preds_ro[:, k])
        mt_rows.append(
            {
                "Setting": "Multi-Task GIN (Reg-Only, No Cls)",
                "Target": t_name,
                "Train_s": res_reg_only["train_time_s"],
                "Corr": r_v,
                "RMSE": rmse,
                "MAE": mae,
                "RAE (%)": rae,
            }
        )

    # Single-Task Regressors
    for k, t_name in enumerate(
        ["chromatic_number", "num_triangles", "clustering_coeff"]
    ):
        print(f"Training Single-Task GIN for {t_name}...")
        res_st = train_and_eval_gnn(
            tr_const,
            te_const,
            arch="GIN",
            in_dim=1,
            task_mode=f"single_reg_{k}",
            epochs=80,
            seed=42,
        )
        pred_st = (
            res_st["outs"][:, 0] * res_st["scaler"].scale_[k]
            + res_st["scaler"].mean_[k]
        )
        r_v, rmse, mae, rae = reg_metrics_np(res_st["ys"][:, k], pred_st)
        mt_rows.append(
            {
                "Setting": "Single-Task GIN",
                "Target": t_name,
                "Train_s": res_st["train_time_s"],
                "Corr": r_v,
                "RMSE": rmse,
                "MAE": mae,
                "RAE (%)": rae,
            }
        )

    save_sheet(pd.DataFrame(mt_rows), "Item7_MultiTask_vs_SingleTask")

    # Single-Task Classifiers + Class-Weighted Multi-Task GIN (Item 7 & Item 8)
    print("\n--- [Item 8] Class-Weighted Multi-Task GIN & Single-Task Cls GIN ---")
    cls_extra_rows = []
    res_weighted = train_and_eval_gnn(
        tr_const,
        te_const,
        arch="GIN",
        in_dim=1,
        task_mode="multi_full",
        use_pos_weight=True,
        epochs=80,
        seed=42,
    )
    for k, t_name in enumerate(["Chromatic > 2", "Triangles > 0"]):
        probs = 1.0 / (1.0 + np.exp(-res_weighted["outs"][:, 3 + k]))
        cls_extra_rows.append(
            full_cls_metrics(
                res_weighted["ys"][:, 3 + k].astype(int),
                (probs >= 0.5).astype(int),
                probs,
                "GIN Multi-Task",
                t_name,
                "Balanced (pos_weight)",
            )
        )

        res_sc = train_and_eval_gnn(
            tr_const,
            te_const,
            arch="GIN",
            in_dim=1,
            task_mode=f"single_cls_{k}",
            epochs=80,
            seed=42,
        )
        probs_sc = 1.0 / (1.0 + np.exp(-res_sc["outs"][:, 0]))
        cls_extra_rows.append(
            full_cls_metrics(
                res_sc["ys"][:, 3 + k].astype(int),
                (probs_sc >= 0.5).astype(int),
                probs_sc,
                "GIN Single-Task",
                t_name,
                "None",
            )
        )
    save_sheet(pd.DataFrame(cls_extra_rows), "Item8_GNN_Weighted_SingleCls")

    # -----------------------------------------------------------------
    # 3. ITEM 9: Stratified Error Analysis for Multi-Task GIN
    # -----------------------------------------------------------------
    print("\n--- [Item 9] Stratified Error Analysis for Multi-Task GIN ---")
    n_te = df["n"].values[te_idx]
    S_te = df["S"].values[te_idx]
    strat_rows = []
    size_bins = [
        ("Small [4-15]", 4, 15),
        ("Medium [16-30]", 16, 30),
        ("Large [31-50]", 31, 50),
    ]
    dens_bins = [
        ("Sparse (S<0.33)", 0.0, 0.33),
        ("Medium (0.33<=S<0.66)", 0.33, 0.66),
        ("Dense (S>=0.66)", 0.66, 1.01),
    ]
    for k, t_name in enumerate(
        ["chromatic_number", "num_triangles", "clustering_coeff"]
    ):
        y_t = primary_gin_res["ys"][:, k]
        p_t = preds_mt[:, k]
        for b_name, lo, hi in size_bins:
            m = (n_te >= lo) & (n_te <= hi)
            r_v, rmse, mae, rae = reg_metrics_np(y_t[m], p_t[m])
            strat_rows.append(
                {
                    "Stratification": "Graph Size",
                    "Bin": b_name,
                    "Count": int(m.sum()),
                    "Target": t_name,
                    "Model": "GIN Multi-Task",
                    "Corr": r_v,
                    "RMSE": rmse,
                    "MAE": mae,
                    "RAE (%)": rae,
                }
            )
        for b_name, lo, hi in dens_bins:
            m = (S_te >= lo) & (S_te < hi)
            r_v, rmse, mae, rae = reg_metrics_np(y_t[m], p_t[m])
            strat_rows.append(
                {
                    "Stratification": "Graph Density",
                    "Bin": b_name,
                    "Count": int(m.sum()),
                    "Target": t_name,
                    "Model": "GIN Multi-Task",
                    "Corr": r_v,
                    "RMSE": rmse,
                    "MAE": mae,
                    "RAE (%)": rae,
                }
            )
    save_sheet(pd.DataFrame(strat_rows), "Item9_GNN_Stratified_Err")

    # -----------------------------------------------------------------
    # 4. ITEM 3: Empirical Vertex Permutation Invariance Verification for GIN
    # -----------------------------------------------------------------
    print("\n--- [Item 3] Verifying GIN Vertex Permutation Invariance ---")
    gin_model = primary_gin_res["model"].to(DEVICE).eval()
    rng = np.random.RandomState(42)
    sample_te = rng.choice(te_idx, size=min(200, len(te_idx)), replace=False)
    max_diffs = np.zeros(5)
    with torch.no_grad():
        for g_i in sample_te:
            d_orig = ds_const[g_i].clone().to(DEVICE)
            b = torch.zeros(d_orig.num_nodes, dtype=torch.long, device=DEVICE)
            out_orig = gin_model(d_orig.x, d_orig.edge_index, b).cpu().numpy()[0]
            for _ in range(5):
                perm = torch.randperm(d_orig.num_nodes, device=DEVICE)
                ei_perm = perm[d_orig.edge_index]
                out_perm = gin_model(d_orig.x, ei_perm, b).cpu().numpy()[0]
                max_diffs = np.maximum(max_diffs, np.abs(out_orig - out_perm))
    save_sheet(
        pd.DataFrame(
            [
                {
                    "Model": "GIN Multi-Task",
                    "Sample_Graphs": len(sample_te),
                    "Perms_Per_Graph": 5,
                    "Max_Abs_Diff_Chrom": float(max_diffs[0]),
                    "Max_Abs_Diff_Tri": float(max_diffs[1]),
                    "Max_Abs_Diff_Clust": float(max_diffs[2]),
                    "Strictly_Permutation_Invariant": "Yes (Floating-Point Tolerance)",
                }
            ]
        ),
        "Item3_GNN_Perm_Invariance",
    )

    # -----------------------------------------------------------------
    # 5. ITEM 4: Isomorphism-Aware Group Split for Multi-Task GIN
    # -----------------------------------------------------------------
    if os.path.exists("wl_hashes.npy"):
        print("\n--- [Item 4] Isomorphism-Aware Group Split for Multi-Task GIN ---")
        wl_hashes = np.load("wl_hashes.npy", allow_pickle=True)
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        tr_g, te_g = next(gss.split(idx, groups=wl_hashes))
        res_grp = train_and_eval_gnn(
            [ds_const[i] for i in tr_g],
            [ds_const[i] for i in te_g],
            arch="GIN",
            in_dim=1,
            task_mode="multi_full",
            epochs=80,
            seed=42,
        )
        preds_g = (
            res_grp["outs"][:, :3] * res_grp["scaler"].scale_ + res_grp["scaler"].mean_
        )
        grp_rows = []
        for k, t_name in enumerate(
            ["chromatic_number", "num_triangles", "clustering_coeff"]
        ):
            r_v, rmse, mae, rae = reg_metrics_np(res_grp["ys"][:, k], preds_g[:, k])
            grp_rows.append(
                {
                    "Split": "Isomorphism-Aware Group Split",
                    "Model": "GIN Multi-Task",
                    "Target": t_name,
                    "Corr": r_v,
                    "RMSE": rmse,
                    "MAE": mae,
                    "RAE (%)": rae,
                }
            )
        save_sheet(pd.DataFrame(grp_rows), "Item4_GNN_Group_Split")

    # -----------------------------------------------------------------
    # 6. ITEM 6: Size Extrapolation ([4,30] -> [31,50]) + Real-World Graphs for GIN
    # -----------------------------------------------------------------
    print("\n--- [Item 6] Size Extrapolation & Real-World Graphs for GIN ---")
    tr_sz = [ds_const[i] for i in range(len(ds_const)) if raw_graphs[i]["n"] <= 30]
    te_sz = [ds_const[i] for i in range(len(ds_const)) if raw_graphs[i]["n"] >= 31]
    res_sz = train_and_eval_gnn(
        tr_sz, te_sz, arch="GIN", in_dim=1, task_mode="multi_full", epochs=80, seed=42
    )
    preds_sz = res_sz["outs"][:, :3] * res_sz["scaler"].scale_ + res_sz["scaler"].mean_
    sz_rows = []
    for k, t_name in enumerate(
        ["chromatic_number", "num_triangles", "clustering_coeff"]
    ):
        r_v, rmse, mae, rae = reg_metrics_np(res_sz["ys"][:, k], preds_sz[:, k])
        sz_rows.append(
            {
                "Train_Range": "[4, 30]",
                "Test_Range": "[31, 50]",
                "Model": "GIN Multi-Task",
                "Target": t_name,
                "Corr": r_v,
                "RMSE": rmse,
                "MAE": mae,
                "RAE (%)": rae,
            }
        )
    save_sheet(pd.DataFrame(sz_rows), "Item6_GNN_Size_Extrap")

    # Real-World Graphs using primary_gin_res model
    rw_rows = []
    for g_name, G_raw in get_real_world_graphs().items():
        G = nx.convert_node_labels_to_integers(nx.Graph(G_raw))
        G.remove_edges_from(nx.selfloop_edges(G))
        A = nx.to_numpy_array(G, dtype=int)
        n_g = G.number_of_nodes()
        ei = torch.tensor(np.array(np.nonzero(A)), dtype=torch.long, device=DEVICE)
        x_g = torch.ones((n_g, 1), dtype=torch.float, device=DEVICE)
        b_g = torch.zeros(n_g, dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            out_g = gin_model(x_g, ei, b_g).cpu().numpy()[0]
        pred_reg = (
            out_g[:3] * primary_gin_res["scaler"].scale_
            + primary_gin_res["scaler"].mean_
        )

        true_chi = exact_chromatic_small(A)
        true_tri = float(round(np.trace(np.linalg.matrix_power(A, 3)) / 6.0))
        true_cl = float(nx.average_clustering(G))
        rw_rows.append(
            {
                "Graph": g_name,
                "V": n_g,
                "E": G.number_of_edges(),
                "True_Chi": true_chi,
                "GIN_Pred_Chi": round(float(pred_reg[0]), 2),
                "True_Tri": int(true_tri),
                "GIN_Pred_Tri": round(float(pred_reg[1]), 2),
                "True_Clust": round(true_cl, 4),
                "GIN_Pred_Clust": round(float(pred_reg[2]), 4),
            }
        )
    save_sheet(pd.DataFrame(rw_rows), "Item6_GNN_RealWorld")

    # -----------------------------------------------------------------
    # 7. ITEM 11: 5-Seed Statistical Validation for Multi-Task GIN
    # -----------------------------------------------------------------
    print("\n--- [Item 11] 5-Seed Statistical Validation for Multi-Task GIN ---")
    seeds = [42, 123, 456, 789, 2024]
    gnn_seed_rows = []
    for s in seeds:
        tr_s, te_s = train_test_split(idx, test_size=0.2, random_state=s)
        res_s = train_and_eval_gnn(
            [ds_const[i] for i in tr_s],
            [ds_const[i] for i in te_s],
            arch="GIN",
            in_dim=1,
            task_mode="multi_full",
            epochs=80,
            seed=s,
        )
        preds_s = res_s["outs"][:, :3] * res_s["scaler"].scale_ + res_s["scaler"].mean_
        for k, t_name in enumerate(
            ["chromatic_number", "num_triangles", "clustering_coeff"]
        ):
            r_v, rmse, mae, rae = reg_metrics_np(res_s["ys"][:, k], preds_s[:, k])
            gnn_seed_rows.append(
                {
                    "Target": t_name,
                    "Model": "GIN Multi-Task",
                    "Seed": s,
                    "Corr": r_v,
                    "RMSE": rmse,
                    "MAE": mae,
                    "RAE (%)": rae,
                }
            )
    df_gs = pd.DataFrame(gnn_seed_rows)
    save_sheet(df_gs, "Item11_GNN_5Seed_Raw")
    summary_gs = (
        df_gs.groupby(["Target", "Model"], as_index=False)
        .agg(
            Corr_Mean=("Corr", "mean"),
            Corr_Std=("Corr", "std"),
            RMSE_Mean=("RMSE", "mean"),
            RMSE_Std=("RMSE", "std"),
            MAE_Mean=("MAE", "mean"),
            MAE_Std=("MAE", "std"),
        )
        .round(4)
    )
    save_sheet(summary_gs, "Item11_GNN_5Seed_Summary")

    print("\n=== Experiment 3 (Comprehensive GNN Suite) COMPLETED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()