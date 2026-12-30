"""
Experiment 1: Feature Analysis, Ablation, Permutation Invariance, Isomorphism Leakage,
and Dataset Statistical Summary (Covers Advisor Items 1, 2, 3, 4, 5).

Reuses existing 'graph_properties_dataset.csv' and 'unified_graphs.pt' in the project root.
"""

import os
import warnings
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from scipy.stats import pearsonr
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from revision_logger import log_environment_info, save_sheet

warnings.filterwarnings("ignore")

FEATURE_COLS = [
    "n",
    "nnz",
    "avg_nnz",
    "tril_nnz",
    "nc",
    "r",
    "F",
    "lowband",
    "upband",
    "maxband",
    "S",
    "l",
    "max_S",
    "min_S",
]
INVARIANT_FEATURES = [
    c for c in FEATURE_COLS if c not in ("lowband", "upband", "maxband")
]
# Non-collinear compact subset removing algebraically redundant pairs (tril_nnz=nnz/2, F=sqrt(nnz), l=S/2, r=1/S)
COMPACT_FEATURES = ["n", "avg_nnz", "nc", "S", "max_S", "min_S"]
TARGET_COLS = ["chromatic_number", "num_triangles", "clustering_coeff"]


def extract_features_from_adj(A):
    n = A.shape[0]
    nnz = np.count_nonzero(A)
    col_sums = np.sum(A, axis=0)
    avg_nnz = np.mean(col_sums)
    tril_nnz = np.count_nonzero(np.tril(A, -1))
    nc = np.count_nonzero(col_sums > 0)
    r = (n * n) / nnz
    F = np.linalg.norm(A, "fro")
    nonzero_rows, nonzero_cols = np.nonzero(A)
    lowband = np.max(nonzero_rows - nonzero_cols)
    upband = np.max(nonzero_cols - nonzero_rows)
    maxband = np.max(nonzero_rows) - np.min(nonzero_cols)
    S = nnz / (n * n)
    l = tril_nnz / (n * n)
    max_S = np.max(col_sums)
    min_S = np.min(col_sums)
    return [
        n,
        nnz,
        avg_nnz,
        tril_nnz,
        nc,
        r,
        F,
        lowband,
        upband,
        maxband,
        S,
        l,
        max_S,
        min_S,
    ]


def reg_metrics(y_true, y_pred):
    r_val, _ = pearsonr(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    rae = float(
        (np.sum(np.abs(y_pred - y_true)) / np.sum(np.abs(np.mean(y_true) - y_true)))
        * 100.0
    )
    return round(float(r_val), 4), round(rmse, 4), round(mae, 4), round(rae, 4)


# =====================================================================
# ITEM 5: Complete Dataset Statistical Summary
# =====================================================================
def run_item5_dataset_stats(df):
    print("\n--- [Item 5] Computing Dataset Statistical Summary ---")
    df_stats = df.copy()
    df_stats["num_edges"] = df_stats["tril_nnz"]
    df_stats["edge_density"] = (2.0 * df_stats["tril_nnz"]) / (
        df_stats["n"] * (df_stats["n"] - 1)
    )

    cols = [
        "n",
        "num_edges",
        "edge_density",
        "chromatic_number",
        "num_triangles",
        "clustering_coeff",
    ]
    rows = []
    for c in cols:
        s = df_stats[c]
        rows.append(
            {
                "Property": c,
                "Count": int(len(s)),
                "Min": round(float(s.min()), 4),
                "Q25": round(float(s.quantile(0.25)), 4),
                "Median": round(float(s.median()), 4),
                "Mean": round(float(s.mean()), 4),
                "Std": round(float(s.std()), 4),
                "Q75": round(float(s.quantile(0.75)), 4),
                "Max": round(float(s.max()), 4),
            }
        )
    save_sheet(pd.DataFrame(rows), "Item5_Dataset_Stats")


# =====================================================================
# ITEM 1: Correlation Matrix, VIF & Feature Subset Selection
# =====================================================================
def run_item1_feature_analysis(df):
    print("\n--- [Item 1] Feature Correlation, VIF & Subset Selection ---")
    X_df = df[FEATURE_COLS]
    corr_mat = X_df.corr()

    # Plot correlation heatmap
    plt.figure(figsize=(11, 9))
    sns.heatmap(
        corr_mat,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 8},
    )
    plt.title(
        "Pearson Correlation Matrix of the 14 Adjacency-Matrix Features",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig("Fig_Rev1_Corr_Heatmap.png", dpi=300)
    plt.close()
    print("Saved Fig_Rev1_Corr_Heatmap.png")

    # Save correlation with targets
    corr_targets = (
        df[FEATURE_COLS + TARGET_COLS]
        .corr()
        .loc[FEATURE_COLS, TARGET_COLS]
        .reset_index()
    )
    corr_targets.rename(columns={"index": "Feature"}, inplace=True)
    save_sheet(corr_targets.round(4), "Item1_Feature_Target_Corr")

    # Compute VIF via OLS R^2 on each feature against the remaining 13
    X_vals = X_df.values
    vif_rows = []
    for i, feat in enumerate(FEATURE_COLS):
        y_i = X_vals[:, i]
        X_other = np.delete(X_vals, i, axis=1)
        lr = LinearRegression()
        lr.fit(X_other, y_i)
        r2 = lr.score(X_other, y_i)
        vif = float("inf") if r2 >= 0.9999999 else 1.0 / (1.0 - r2)
        vif_rows.append(
            {
                "Feature": feat,
                "R2_with_Others": round(float(r2), 6),
                "VIF": (
                    round(vif, 2) if np.isfinite(vif) else "Inf (Exact Collinearity)"
                ),
            }
        )
    save_sheet(pd.DataFrame(vif_rows), "Item1_Feature_VIF")

    # Compare All 14 vs. 11 Permutation-Invariant vs. 6 Compact Non-Collinear features
    idx = np.arange(len(df))
    tr_idx, te_idx = train_test_split(idx, test_size=0.2, random_state=42)

    subsets = {
        "All 14 Features": FEATURE_COLS,
        "11 Invariant Features (No Bandwidth)": INVARIANT_FEATURES,
        "6 Compact Non-Collinear Features": COMPACT_FEATURES,
    }
    sub_rows = []
    for sub_name, cols in subsets.items():
        X_tr, X_te = df[cols].values[tr_idx], df[cols].values[te_idx]
        for target in TARGET_COLS:
            y_tr, y_te = df[target].values[tr_idx], df[target].values[te_idx]
            model = HistGradientBoostingRegressor(random_state=42)
            model.fit(X_tr, y_tr)
            preds = model.predict(X_te)
            r_v, rmse, mae, rae = reg_metrics(y_te, preds)
            sub_rows.append(
                {
                    "Feature_Subset": sub_name,
                    "Num_Features": len(cols),
                    "Model": "HistGradientBoosting",
                    "Target": target,
                    "Corr": r_v,
                    "RMSE": rmse,
                    "MAE": mae,
                    "RAE (%)": rae,
                }
            )
    save_sheet(pd.DataFrame(sub_rows), "Item1_Subset_Comparison")


# =====================================================================
# ITEM 2: Feature Ablation, Permutation Importance & Optional SHAP
# =====================================================================
def run_item2_ablation_and_importance(df):
    print("\n--- [Item 2] Feature Ablation, Permutation Importance & SHAP ---")
    idx = np.arange(len(df))
    tr_idx, te_idx = train_test_split(idx, test_size=0.2, random_state=42)

    X_tr = df[FEATURE_COLS].values[tr_idx]
    X_te = df[FEATURE_COLS].values[te_idx]

    # 2A. Group & Leave-One-Group-Out Ablation
    feature_groups = {
        "Full (14 Features)": [],
        "Without Bandwidth (lowband, upband, maxband)": [
            "lowband",
            "upband",
            "maxband",
        ],
        "Without Density Ratios (S, l, r)": ["S", "l", "r"],
        "Without Degree Extremes (max_S, min_S)": ["max_S", "min_S"],
        "Without Edge Counts (nnz, tril_nnz, F, avg_nnz)": [
            "nnz",
            "tril_nnz",
            "F",
            "avg_nnz",
        ],
        "Without Vertex Counts (n, nc)": ["n", "nc"],
    }

    ablation_rows = []
    for grp_name, drop_cols in feature_groups.items():
        keep_cols = [c for c in FEATURE_COLS if c not in drop_cols]
        Xtr_g = df[keep_cols].values[tr_idx]
        Xte_g = df[keep_cols].values[te_idx]
        for target in TARGET_COLS:
            y_tr, y_te = df[target].values[tr_idx], df[target].values[te_idx]
            reg = HistGradientBoostingRegressor(random_state=42)
            reg.fit(Xtr_g, y_tr)
            preds = reg.predict(Xte_g)
            r_v, rmse, mae, rae = reg_metrics(y_te, preds)
            ablation_rows.append(
                {
                    "Experiment": grp_name,
                    "Num_Features": len(keep_cols),
                    "Target": target,
                    "Corr": r_v,
                    "RMSE": rmse,
                    "MAE": mae,
                    "RAE (%)": rae,
                }
            )
    save_sheet(pd.DataFrame(ablation_rows), "Item2_Feature_Ablation")

    # 2B. Permutation Importance across two model families (RF & HistGradientBoosting)
    # Use a 5,000-sample subset of X_te for fast, stable permutation importance
    rng = np.random.RandomState(42)
    sub_te = rng.choice(len(X_te), size=min(5000, len(X_te)), replace=False)
    perm_rows = []

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax_i, target in enumerate(TARGET_COLS):
        y_tr, y_te = df[target].values[tr_idx], df[target].values[te_idx]
        for m_name, model in [
            ("HistGradientBoosting", HistGradientBoostingRegressor(random_state=42)),
            (
                "Random Forest",
                RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1),
            ),
        ]:
            model.fit(X_tr, y_tr)
            pi = permutation_importance(
                model,
                X_te[sub_te],
                y_te[sub_te],
                n_repeats=5,
                random_state=42,
                scoring="neg_root_mean_squared_error",
                n_jobs=-1,
            )
            for f_i, feat in enumerate(FEATURE_COLS):
                perm_rows.append(
                    {
                        "Target": target,
                        "Model": m_name,
                        "Feature": feat,
                        "Perm_Importance_Mean": round(
                            float(pi.importances_mean[f_i]), 5
                        ),
                        "Perm_Importance_Std": round(float(pi.importances_std[f_i]), 5),
                    }
                )
            if m_name == "HistGradientBoosting":
                order = np.argsort(pi.importances_mean)[::-1]
                axes[ax_i].barh(
                    [FEATURE_COLS[k] for k in order][::-1],
                    pi.importances_mean[order][::-1],
                    color="#1F4E78",
                )
                axes[ax_i].set_title(
                    f"Perm. Importance: {target}", fontsize=11, fontweight="bold"
                )
                axes[ax_i].set_xlabel("RMSE Increase When Permuted")

    plt.tight_layout()
    plt.savefig("Fig_Rev2_Perm_Importance.png", dpi=300)
    plt.close()
    print("Saved Fig_Rev2_Perm_Importance.png")
    save_sheet(pd.DataFrame(perm_rows), "Item2_Permutation_Importance")

    # 2C. Optional SHAP analysis (if shap is installed)
    try:
        import shap

        print("Running SHAP analysis on 1,000 test samples...")
        shap_rows = []
        sub_shap = rng.choice(len(X_te), size=min(1000, len(X_te)), replace=False)
        for target in TARGET_COLS:
            y_tr = df[target].values[tr_idx]
            model = HistGradientBoostingRegressor(random_state=42)
            model.fit(X_tr, y_tr)
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X_te[sub_shap])
            mean_abs = np.mean(np.abs(sv), axis=0)
            for f_i, feat in enumerate(FEATURE_COLS):
                shap_rows.append(
                    {
                        "Target": target,
                        "Feature": feat,
                        "Mean_Abs_SHAP": round(float(mean_abs[f_i]), 5),
                    }
                )
        save_sheet(pd.DataFrame(shap_rows), "Item2_SHAP_Importance")
    except ImportError:
        print(
            "Note: 'shap' is not installed; skipped SHAP table (Permutation Importance + Ablation completed)."
        )


# =====================================================================
# ITEM 3: Permutation Invariance Test (K=5 random vertex relabelings)
# =====================================================================
def run_item3_permutation_invariance(df, raw_graphs):
    print("\n--- [Item 3] Vertex Permutation Invariance Evaluation ---")
    idx = np.arange(len(df))
    tr_idx, te_idx = train_test_split(idx, test_size=0.2, random_state=42)

    # Sample 1,000 test graphs for K=5 random permutations each (5,000 permuted matrices)
    rng = np.random.RandomState(42)
    sample_te = rng.choice(te_idx, size=min(1000, len(te_idx)), replace=False)
    K = 5

    # Check how much bandwidth features change vs. invariant features
    orig_feats_list = []
    perm_feats_by_k = [[] for _ in range(K)]

    for g_idx in sample_te:
        item = raw_graphs[g_idx]
        n = int(item["n"])
        ei = item["edge_index"].numpy()
        A = np.zeros((n, n), dtype=int)
        A[ei[0], ei[1]] = 1
        orig_feats_list.append(extract_features_from_adj(A))
        for k in range(K):
            p = rng.permutation(n)
            A_perm = A[np.ix_(p, p)]
            perm_feats_by_k[k].append(extract_features_from_adj(A_perm))

    orig_feats = np.array(orig_feats_list)
    perm_feats = np.array(perm_feats_by_k)  # shape: (K, N_sample, 14)

    # Feature-level sensitivity table
    feat_sens_rows = []
    for f_i, feat in enumerate(FEATURE_COLS):
        std_across_k = np.std(perm_feats[:, :, f_i], axis=0)
        frac_changed = np.mean(
            np.any(np.abs(perm_feats[:, :, f_i] - orig_feats[:, f_i]) > 1e-9, axis=0)
        )
        feat_sens_rows.append(
            {
                "Feature": feat,
                "Fraction_Graphs_Changed": round(float(frac_changed), 4),
                "Mean_Std_Across_Permutations": round(float(np.mean(std_across_k)), 4),
                "Max_Std_Across_Permutations": round(float(np.max(std_across_k)), 4),
                "Permutation_Invariant": "Yes" if frac_changed == 0.0 else "No",
            }
        )
    save_sheet(pd.DataFrame(feat_sens_rows), "Item3_Feature_Sensitivity")

    # Model-level prediction stability: 14 features vs. 11 invariant features
    inv_indices = [FEATURE_COLS.index(c) for c in INVARIANT_FEATURES]
    model_rows = []
    for target in TARGET_COLS:
        y_tr = df[target].values[tr_idx]
        y_sample = df[target].values[sample_te]

        for label, f_idx in [
            ("All 14 Features", list(range(14))),
            ("11 Invariant Features", inv_indices),
        ]:
            reg = HistGradientBoostingRegressor(random_state=42)
            reg.fit(df[FEATURE_COLS].values[tr_idx][:, f_idx], y_tr)

            pred_orig = reg.predict(orig_feats[:, f_idx])
            preds_k = np.array([reg.predict(perm_feats[k][:, f_idx]) for k in range(K)])
            pred_std = np.std(preds_k, axis=0)
            max_diff = np.max(np.abs(preds_k - pred_orig[None, :]), axis=0)

            r_o, rmse_o, mae_o, _ = reg_metrics(y_sample, pred_orig)
            # Mean RMSE over all K relabelings (not only the first one)
            rmse_p = round(float(np.mean([reg_metrics(y_sample, pk)[1] for pk in preds_k])), 4)
            model_rows.append(
                {
                    "Target": target,
                    "Feature_Set": label,
                    "Orig_Corr": r_o,
                    "Orig_RMSE": rmse_o,
                    "Permuted_RMSE": rmse_p,
                    "Mean_Pred_Std_Across_5_Perms": round(float(np.mean(pred_std)), 5),
                    "Max_Pred_Diff_Across_5_Perms": round(float(np.max(max_diff)), 5),
                }
            )
    save_sheet(pd.DataFrame(model_rows), "Item3_Model_Perm_Stability")


# =====================================================================
# ITEM 4: Isomorphism-Aware Data Leakage Audit & Group Split Comparison
# =====================================================================
def compute_wl_hashes(raw_graphs):
    """WL graph hash of every graph, in dataset order."""
    wl_hashes = []
    for item in raw_graphs:
        n = int(item["n"])
        G = nx.Graph()
        G.add_nodes_from(range(n))
        ei = item["edge_index"].numpy()
        edges = [(int(u), int(v)) for u, v in zip(ei[0], ei[1]) if u < v]
        G.add_edges_from(edges)
        wl_hashes.append(nx.weisfeiler_lehman_graph_hash(G, iterations=3))

    return np.array(wl_hashes)


def run_item4_isomorphism_leakage(df, raw_graphs):
    print("\n--- [Item 4] Isomorphism Leakage Audit (WL-Hash Grouping) ---")
    wl_hashes = compute_wl_hashes(raw_graphs)
    n_unique_wl = len(np.unique(wl_hashes))

    # Check leakage in original random 80/20 split (random_state=42)
    idx = np.arange(len(df))
    tr_rand, te_rand = train_test_split(idx, test_size=0.2, random_state=42)
    train_hashes = set(wl_hashes[tr_rand])
    leaked_mask = np.array([h in train_hashes for h in wl_hashes[te_rand]])
    n_leaked = int(np.sum(leaked_mask))

    # GroupShuffleSplit (strictly zero WL-hash overlap between train and test)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_grp, te_grp = next(gss.split(idx, groups=wl_hashes))

    audit_summary = pd.DataFrame(
        [
            {
                "Total_Graphs": len(df),
                "Unique_WL_Classes": n_unique_wl,
                "Random_Split_Test_Size": len(te_rand),
                "Random_Split_WL_Overlap_Count": n_leaked,
                "Random_Split_WL_Overlap_Pct": round(
                    100.0 * n_leaked / len(te_rand), 4
                ),
                "Group_Split_Test_Size": len(te_grp),
                "Group_Split_WL_Overlap_Count": int(np.isin(wl_hashes[te_grp], wl_hashes[tr_grp]).sum()),
            }
        ]
    )
    save_sheet(audit_summary, "Item4_Leakage_Audit")

    # Compare Random Split vs. Isomorphism-Aware Group Split
    X = df[FEATURE_COLS].values
    comp_rows = []
    for split_name, tr_i, te_i in [
        ("Random 80/20 Split", tr_rand, te_rand),
        ("Isomorphism-Aware Group Split", tr_grp, te_grp),
    ]:
        for target in TARGET_COLS:
            y = df[target].values
            reg = HistGradientBoostingRegressor(random_state=42)
            reg.fit(X[tr_i], y[tr_i])
            preds = reg.predict(X[te_i])
            r_v, rmse, mae, rae = reg_metrics(y[te_i], preds)
            comp_rows.append(
                {
                    "Split_Strategy": split_name,
                    "Model": "HistGradientBoosting",
                    "Target": target,
                    "Corr": r_v,
                    "RMSE": rmse,
                    "MAE": mae,
                    "RAE (%)": rae,
                }
            )
    save_sheet(pd.DataFrame(comp_rows), "Item4_Split_Comparison")


def main():
    log_environment_info()
    df = pd.read_csv("graph_properties_dataset.csv")
    raw_graphs = torch.load("unified_graphs.pt", weights_only=True)
    assert len(df) == len(raw_graphs), f"Mismatch: CSV={len(df)}, PT={len(raw_graphs)}"

    run_item5_dataset_stats(df)
    run_item1_feature_analysis(df)
    run_item2_ablation_and_importance(df)
    run_item3_permutation_invariance(df, raw_graphs)
    run_item4_isomorphism_leakage(df, raw_graphs)
    print("\n=== Experiment 1 (Items 1, 2, 3, 4, 5) COMPLETED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
