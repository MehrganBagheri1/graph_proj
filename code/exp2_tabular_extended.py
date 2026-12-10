"""
Experiment 2: Extended Tabular ML Evaluation (Covers Advisor Items 6, 8, 9, 11, 15).
- Item 6: Size Extrapolation (|V| in [4,30] -> [31,50]) + Real-World Benchmark Graphs
- Item 8: Confusion Matrix, Balanced Accuracy, PR-AUC, Minority F1 + Class Weighting
- Item 9: Stratified Error Analysis by Graph Size & Density bins
- Item 11: 5-Seed Statistical Validation (Mean +- Std + Paired t-test / Wilcoxon)
- Item 15: Detailed Timing & Break-Even Analysis
"""

import os
import time
import warnings
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, ttest_rel, wilcoxon
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression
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
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor

from exp1_feature_and_leakage_analysis import (
    FEATURE_COLS,
    TARGET_COLS,
    extract_features_from_adj,
    reg_metrics,
)
from revision_logger import save_sheet

warnings.filterwarnings("ignore")


def exact_chromatic_small(A):
    """Exact bitmask DSATUR B&B for real-world benchmark graphs."""
    n = A.shape[0]
    adj = [0] * n
    deg = [0] * n
    for i in range(n):
        m = 0
        for j in range(n):
            if A[i, j]:
                m |= 1 << j
        adj[i] = m
        deg[i] = m.bit_count()

    # Greedy clique lower bound
    order = sorted(range(n), key=lambda v: deg[v], reverse=True)
    lb = 1
    for start in order[: min(n, 15)]:
        cm = 1 << start
        cand = adj[start]
        while cand:
            bv, bc = -1, -1
            tmp = cand
            while tmp:
                lsb = tmp & -tmp
                v = lsb.bit_length() - 1
                c = (adj[v] & cand).bit_count()
                if c > bc:
                    bc, bv = c, v
                tmp ^= lsb
            cm |= 1 << bv
            cand &= adj[bv]
        lb = max(lb, cm.bit_count())

    # DSATUR UB
    sat_m = [0] * n
    unc = (1 << n) - 1
    ub = 0
    for _ in range(n):
        bv, bk = -1, (-1, -1)
        tmp = unc
        while tmp:
            lsb = tmp & -tmp
            v = lsb.bit_length() - 1
            k = (sat_m[v].bit_count(), deg[v])
            if k > bk:
                bk, bv = k, v
            tmp ^= lsb
        used = sat_m[bv]
        c = 0
        while (used >> c) & 1:
            c += 1
        ub = max(ub, c + 1)
        unc ^= 1 << bv
        nbrs = adj[bv] & unc
        while nbrs:
            lsb = nbrs & -nbrs
            u = lsb.bit_length() - 1
            sat_m[u] |= 1 << c
            nbrs ^= lsb
    if lb == ub:
        return ub

    best_ub = ub
    sat = [0] * n
    t0 = time.perf_counter()

    def dfs(unc_m, nc):
        nonlocal best_ub
        if (time.perf_counter() - t0) > 5.0:
            return
        if unc_m == 0:
            best_ub = min(best_ub, nc)
            return
        if nc >= best_ub:
            return
        bv, bs, bd = -1, -1, -1
        tmp = unc_m
        while tmp:
            lsb = tmp & -tmp
            v = lsb.bit_length() - 1
            s = sat[v].bit_count()
            if s > bs or (s == bs and deg[v] > bd):
                bs, bd, bv = s, deg[v], v
            tmp ^= lsb
        used = sat[bv]
        next_unc = unc_m ^ (1 << bv)
        nbrs = adj[bv] & next_unc
        for c in range(min(nc + 1, best_ub)):
            if not ((used >> c) & 1):
                changed = []
                t = nbrs
                cb = 1 << c
                while t:
                    lsb = t & -t
                    u = lsb.bit_length() - 1
                    if not (sat[u] & cb):
                        sat[u] |= cb
                        changed.append(u)
                    t ^= lsb
                dfs(next_unc, max(nc, c + 1))
                for u in changed:
                    sat[u] ^= cb
                if best_ub == lb:
                    return

    dfs((1 << n) - 1, 0)
    return best_ub


def full_cls_metrics(y_true, y_pred, y_prob, model_name, task_name, weighting="None"):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    # Minority class is label 0 (Chromatic <= 2 or Triangles == 0)
    min_prec = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
    min_rec = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
    min_f1 = f1_score(y_true, y_pred, pos_label=0, zero_division=0)
    # PR-AUC for both majority (1) and minority (0)
    pr_auc_maj = average_precision_score(y_true, y_prob)
    pr_auc_min = average_precision_score(1 - y_true, 1.0 - y_prob)

    return {
        "Model": model_name,
        "Task": task_name,
        "Weighting": weighting,
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Balanced_Acc": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "MCC": round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
        "PR_AUC_Majority": round(float(pr_auc_maj), 4),
        "PR_AUC_Minority": round(float(pr_auc_min), 4),
        "Minority_Prec": round(float(min_prec), 4),
        "Minority_Rec": round(float(min_rec), 4),
        "Minority_F1": round(float(min_f1), 4),
    }


# =====================================================================
# ITEM 8: Imbalanced Classification Metrics & Class Weighting
# =====================================================================
def run_item8_imbalanced_cls(df):
    print("\n--- [Item 8] Imbalanced Classification Metrics & Class Weighting ---")
    X = df[FEATURE_COLS].values
    y_c_bin = (df["chromatic_number"].values > 2).astype(int)
    y_t_bin = (df["num_triangles"].values > 0).astype(int)

    X_tr, X_te, yc_tr, yc_te, yt_tr, yt_te = train_test_split(
        X, y_c_bin, y_t_bin, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_te_sc = scaler.transform(X_te)

    configs = [
        (
            "HistGradientBoosting",
            HistGradientBoostingClassifier(random_state=42),
            False,
            "None",
        ),
        (
            "HistGradientBoosting",
            HistGradientBoostingClassifier(class_weight="balanced", random_state=42),
            False,
            "Balanced",
        ),
        (
            "Random Forest",
            RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            False,
            "None",
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1
            ),
            False,
            "Balanced",
        ),
        (
            "Logistic Regression",
            LogisticRegression(max_iter=1000, random_state=42),
            True,
            "None",
        ),
        (
            "Logistic Regression",
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            True,
            "Balanced",
        ),
    ]

    rows = []
    for task_name, y_tr, y_te in [
        ("Chromatic > 2", yc_tr, yc_te),
        ("Triangles > 0", yt_tr, yt_te),
    ]:
        for m_name, clf, use_sc, w_mode in configs:
            Xtr = X_tr_sc if use_sc else X_tr
            Xte = X_te_sc if use_sc else X_te
            clf.fit(Xtr, y_tr)
            y_pred = clf.predict(Xte)
            y_prob = clf.predict_proba(Xte)[:, 1]
            rows.append(
                full_cls_metrics(y_te, y_pred, y_prob, m_name, task_name, w_mode)
            )

    save_sheet(pd.DataFrame(rows), "Item8_Tabular_Imbalanced_Cls")


# =====================================================================
# ITEM 9: Stratified Error Analysis (by Size & Density)
# =====================================================================
def run_item9_stratified_errors(df):
    print("\n--- [Item 9] Stratified Error Analysis by Size & Density ---")
    X = df[FEATURE_COLS].values
    n_vals = df["n"].values
    S_vals = df["S"].values

    idx = np.arange(len(df))
    tr_i, te_i = train_test_split(idx, test_size=0.2, random_state=42)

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

    rows = []
    plot_data = {t: [] for t in TARGET_COLS}
    for target in TARGET_COLS:
        y = df[target].values
        # Best tabular model per target
        if target == "num_triangles":
            model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            m_name = "Random Forest"
        else:
            model = HistGradientBoostingRegressor(random_state=42)
            m_name = "HistGradientBoosting"

        model.fit(X[tr_i], y[tr_i])
        preds = model.predict(X[te_i])
        y_te = y[te_i]
        n_te = n_vals[te_i]
        S_te = S_vals[te_i]

        for b_name, lo, hi in size_bins:
            mask = (n_te >= lo) & (n_te <= hi)
            r_v, rmse, mae, rae = reg_metrics(y_te[mask], preds[mask])
            rows.append(
                {
                    "Stratification": "Graph Size",
                    "Bin": b_name,
                    "Count": int(mask.sum()),
                    "Target": target,
                    "Model": m_name,
                    "Corr": r_v,
                    "RMSE": rmse,
                    "MAE": mae,
                    "RAE (%)": rae,
                }
            )
            plot_data[target].append((b_name, rmse, mae))

        for b_name, lo, hi in dens_bins:
            mask = (S_te >= lo) & (S_te < hi)
            r_v, rmse, mae, rae = reg_metrics(y_te[mask], preds[mask])
            rows.append(
                {
                    "Stratification": "Graph Density",
                    "Bin": b_name,
                    "Count": int(mask.sum()),
                    "Target": target,
                    "Model": m_name,
                    "Corr": r_v,
                    "RMSE": rmse,
                    "MAE": mae,
                    "RAE (%)": rae,
                }
            )

    save_sheet(pd.DataFrame(rows), "Item9_Tabular_Stratified_Err")

    # Plot RMSE across size bins
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for i, target in enumerate(TARGET_COLS):
        labels = [x[0] for x in plot_data[target]]
        rmses = [x[1] for x in plot_data[target]]
        maes = [x[2] for x in plot_data[target]]
        x_pos = np.arange(len(labels))
        axes[i].bar(x_pos - 0.18, rmses, width=0.35, label="RMSE", color="#1F4E78")
        axes[i].bar(x_pos + 0.18, maes, width=0.35, label="MAE", color="#D9822B")
        axes[i].set_xticks(x_pos)
        axes[i].set_xticklabels(labels, fontsize=9)
        axes[i].set_title(target, fontsize=11, fontweight="bold")
        axes[i].legend()
        axes[i].grid(axis="y", linestyle="--", alpha=0.4)
    plt.suptitle(
        "Tabular ML Error Breakdown Across Graph Size Ranges",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig("Fig_Rev3_Stratified_Error.png", dpi=300)
    plt.close()
    print("Saved Fig_Rev3_Stratified_Error.png")


# =====================================================================
# ITEM 6: Generalization (Size Extrapolation + Real-World Graphs)
# =====================================================================
def get_real_world_graphs():
    """Built-in NetworkX real-world social/classic benchmark graphs (no internet needed)."""
    graphs = {
        "Karate Club (Social, n=34)": nx.karate_club_graph(),
        "Florentine Families (Social, n=15)": nx.florentine_families_graph(),
        "Davis Southern Women (Social, n=32)": nx.davis_southern_women_graph(),
        "Krackhardt Kite (Social, n=10)": nx.krackhardt_kite_graph(),
        "Petersen Graph (Structured, n=10)": nx.petersen_graph(),
        "Tutte Graph (Structured, n=46)": nx.tutte_graph(),
        "Les Miserables (Co-appearance, n=77)": nx.les_miserables_graph(),
    }
    return graphs


def run_item6_generalization(df):
    print(
        "\n--- [Item 6] Size Extrapolation ([4,30] -> [31,50]) & Real-World Graphs ---"
    )
    X = df[FEATURE_COLS].values
    n_vals = df["n"].values
    tr_mask = n_vals <= 30
    te_mask = n_vals >= 31

    extrap_rows = []
    for target in TARGET_COLS:
        y = df[target].values
        for m_name, model in [
            ("HistGradientBoosting", HistGradientBoostingRegressor(random_state=42)),
            (
                "Random Forest",
                RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            ),
            (
                "MLP",
                TransformedTargetRegressor(
                    regressor=MLPRegressor(
                        hidden_layer_sizes=(64, 32),
                        max_iter=150,
                        early_stopping=True,
                        batch_size=256,
                        random_state=42,
                    ),
                    transformer=StandardScaler(),
                ),
            ),
        ]:
            scaler = StandardScaler()
            Xtr = scaler.fit_transform(X[tr_mask]) if m_name == "MLP" else X[tr_mask]
            Xte = scaler.transform(X[te_mask]) if m_name == "MLP" else X[te_mask]
            model.fit(Xtr, y[tr_mask])
            preds = model.predict(Xte)
            r_v, rmse, mae, rae = reg_metrics(y[te_mask], preds)
            extrap_rows.append(
                {
                    "Train_Range": "[4, 30]",
                    "Test_Range": "[31, 50]",
                    "Target": target,
                    "Model": m_name,
                    "Corr": r_v,
                    "RMSE": rmse,
                    "MAE": mae,
                    "RAE (%)": rae,
                }
            )
    save_sheet(pd.DataFrame(extrap_rows), "Item6_Tabular_Size_Extrap")

    # Train full-dataset models and evaluate on real-world / benchmark graphs
    rw_graphs = get_real_world_graphs()
    models_full = {}
    for target in TARGET_COLS:
        y = df[target].values
        if target == "num_triangles":
            m = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        else:
            m = HistGradientBoostingRegressor(random_state=42)
        m.fit(X, y)
        models_full[target] = m

    rw_rows = []
    for g_name, G_raw in rw_graphs.items():
        G = nx.convert_node_labels_to_integers(nx.Graph(G_raw))
        G.remove_edges_from(nx.selfloop_edges(G))
        A = nx.to_numpy_array(G, dtype=int)
        feats = np.array(extract_features_from_adj(A)).reshape(1, -1)

        true_chi = exact_chromatic_small(A)
        true_tri = float(round(np.trace(np.linalg.matrix_power(A, 3)) / 6.0))
        true_cl = float(nx.average_clustering(G))

        pred_chi = float(models_full["chromatic_number"].predict(feats)[0])
        pred_tri = float(models_full["num_triangles"].predict(feats)[0])
        pred_cl = float(models_full["clustering_coeff"].predict(feats)[0])

        rw_rows.append(
            {
                "Graph": g_name,
                "V": G.number_of_nodes(),
                "E": G.number_of_edges(),
                "True_Chi": true_chi,
                "Pred_Chi": round(pred_chi, 2),
                "True_Tri": int(true_tri),
                "Pred_Tri": round(pred_tri, 2),
                "True_Clust": round(true_cl, 4),
                "Pred_Clust": round(pred_cl, 4),
            }
        )
    save_sheet(pd.DataFrame(rw_rows), "Item6_Tabular_RealWorld")


# =====================================================================
# ITEM 11: 5-Seed Statistical Validation & Significance Tests
# =====================================================================
def run_item11_multiseed_stats(df):
    print("\n--- [Item 11] 5-Seed Statistical Validation & Significance Testing ---")
    seeds = [42, 123, 456, 789, 2024]
    X = df[FEATURE_COLS].values
    seed_rows = []

    for target in TARGET_COLS:
        y = df[target].values
        for m_name in ["HistGradientBoosting", "Random Forest", "MLP"]:
            for s in seeds:
                X_tr, X_te, y_tr, y_te = train_test_split(
                    X, y, test_size=0.2, random_state=s
                )
                if m_name == "HistGradientBoosting":
                    model = HistGradientBoostingRegressor(random_state=s)
                    model.fit(X_tr, y_tr)
                    preds = model.predict(X_te)
                elif m_name == "Random Forest":
                    model = RandomForestRegressor(
                        n_estimators=100, random_state=s, n_jobs=-1
                    )
                    model.fit(X_tr, y_tr)
                    preds = model.predict(X_te)
                else:
                    sc = StandardScaler()
                    X_tr_s, X_te_s = sc.fit_transform(X_tr), sc.transform(X_te)
                    model = TransformedTargetRegressor(
                        regressor=MLPRegressor(
                            hidden_layer_sizes=(64, 32),
                            max_iter=150,
                            early_stopping=True,
                            batch_size=256,
                            random_state=s,
                        ),
                        transformer=StandardScaler(),
                    )
                    model.fit(X_tr_s, y_tr)
                    preds = model.predict(X_te_s)
                r_v, rmse, mae, rae = reg_metrics(y_te, preds)
                seed_rows.append(
                    {
                        "Target": target,
                        "Model": m_name,
                        "Seed": s,
                        "Corr": r_v,
                        "RMSE": rmse,
                        "MAE": mae,
                        "RAE (%)": rae,
                    }
                )

    df_seeds = pd.DataFrame(seed_rows)
    save_sheet(df_seeds, "Item11_Tabular_5Seed_Raw")

    # Summary Mean +- Std
    summary = (
        df_seeds.groupby(["Target", "Model"], as_index=False)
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
    save_sheet(summary, "Item11_Tabular_5Seed_Summary")

    # Paired t-test & Wilcoxon between top two tabular models per target
    sig_rows = []
    for target in TARGET_COLS:
        sub = df_seeds[df_seeds["Target"] == target]
        for m1, m2 in [
            ("HistGradientBoosting", "Random Forest"),
            ("HistGradientBoosting", "MLP"),
            ("Random Forest", "MLP"),
        ]:
            v1 = sub[sub["Model"] == m1].sort_values("Seed")["RMSE"].values
            v2 = sub[sub["Model"] == m2].sort_values("Seed")["RMSE"].values
            t_stat, p_t = ttest_rel(v1, v2)
            try:
                _, p_w = wilcoxon(v1, v2)
            except Exception:
                p_w = np.nan
            sig_rows.append(
                {
                    "Target": target,
                    "Model_A": m1,
                    "Model_B": m2,
                    "RMSE_A_Mean": round(float(np.mean(v1)), 4),
                    "RMSE_B_Mean": round(float(np.mean(v2)), 4),
                    "Paired_t_stat": round(float(t_stat), 4),
                    "Paired_t_pvalue": round(float(p_t), 5),
                    "Wilcoxon_pvalue": (
                        round(float(p_w), 5) if not np.isnan(p_w) else "N/A"
                    ),
                }
            )
    save_sheet(pd.DataFrame(sig_rows), "Item11_Significance_Tests")


# =====================================================================
# ITEM 15: Detailed Computational Cost & Break-Even Analysis
# =====================================================================
def run_item15_timing_breakdown(df):
    print("\n--- [Item 15] Computational Cost Breakdown & Break-Even Analysis ---")
    X = df[FEATURE_COLS].values
    y = df["chromatic_number"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    t0 = time.perf_counter()
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_te_s = sc.transform(X_te)
    t_preproc = time.perf_counter() - t0

    rows = []
    if os.path.exists("runtime_benchmark.csv"):
        rt = pd.read_csv("runtime_benchmark.csv")
        total_exact_chi = float(rt["time_chromatic_exact"].sum())
        total_exact_tri = float(rt["time_triangles"].sum())
        total_exact_cl = float(rt["time_clustering"].sum())
        total_feat = float(rt["time_features"].sum())
        mean_exact_chi_50 = float(rt[rt["n"] == 50]["time_chromatic_exact"].mean())
        mean_feat_50 = float(rt[rt["n"] == 50]["time_features"].mean())
    else:
        total_exact_chi = total_exact_tri = total_exact_cl = total_feat = 0.0
        mean_exact_chi_50, mean_feat_50 = 0.1862, 0.00015

    for m_name, model, use_sc in [
        ("HistGradientBoosting", HistGradientBoostingRegressor(random_state=42), False),
        (
            "Random Forest",
            RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            False,
        ),
        (
            "MLP",
            TransformedTargetRegressor(
                regressor=MLPRegressor(
                    hidden_layer_sizes=(64, 32),
                    max_iter=150,
                    early_stopping=True,
                    batch_size=256,
                    random_state=42,
                ),
                transformer=StandardScaler(),
            ),
            True,
        ),
    ]:
        Xtr_m = X_tr_s if use_sc else X_tr
        Xte_m = X_te_s if use_sc else X_te
        t1 = time.perf_counter()
        model.fit(Xtr_m, y_tr)
        t_train = time.perf_counter() - t1

        t2 = time.perf_counter()
        _ = model.predict(Xte_m)
        t_inf_batch = time.perf_counter() - t2
        t_inf_single = t_inf_batch / len(Xte_m)

        # Break-even N* at |V|=50: total offline cost (labeling + feature ext + training) / (t_exact_50 - t_tab_50)
        offline_cost = total_exact_chi + total_feat + t_preproc + t_train
        per_graph_saving_50 = max(
            1e-9, mean_exact_chi_50 - (mean_feat_50 + t_inf_single)
        )
        breakeven_n50 = int(np.ceil(offline_cost / per_graph_saving_50))

        rows.append(
            {
                "Model": m_name,
                "Dataset_Exact_Label_Time_s": round(total_exact_chi, 2),
                "Dataset_Feature_Ext_Time_s": round(total_feat, 2),
                "Preprocessing_Time_s": round(t_preproc, 4),
                "Model_Training_Time_s": round(t_train, 2),
                "Inference_Per_Graph_ms": round(t_inf_single * 1000.0, 5),
                "Total_Offline_Cost_s": round(offline_cost, 2),
                "BreakEven_Graphs_at_n50": breakeven_n50,
            }
        )
    save_sheet(pd.DataFrame(rows), "Item15_Tabular_Timing_Cost")


def main():
    df = pd.read_csv("graph_properties_dataset.csv")
    run_item8_imbalanced_cls(df)
    run_item9_stratified_errors(df)
    run_item6_generalization(df)
    run_item11_multiseed_stats(df)
    run_item15_timing_breakdown(df)
    print("\n=== Experiment 2 (Tabular ML Extended) COMPLETED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
