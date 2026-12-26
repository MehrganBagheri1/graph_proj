import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split


def plot_sample_distribution(df, filename="Fig_Sample_Distribution.png"):
    """
    Plot the number of generated graph samples per vertex count n (matching Fig. 2 of reference papers).
    """
    counts = df["n"].value_counts().sort_index()
    plt.figure(figsize=(12, 4.5))
    bars = plt.bar(counts.index, counts.values, color="#1F4E78", width=0.65)
    for bar in bars:
        h = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max(counts.values) * 0.015,
            f"{int(h)}",
            ha="center",
            va="bottom",
            fontsize=7,
            rotation=90,
        )
    plt.title("The Number of Samples per Graph Size |V|", fontsize=13, fontweight="bold")
    plt.xlabel("|V| (Number of Vertices)", fontsize=11)
    plt.ylabel("Number of Instances", fontsize=11)
    plt.xticks(counts.index, fontsize=8)
    plt.ylim(0, max(counts.values) * 1.18)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()
    print(f"Saved {filename}")


def plot_time_improvement(
    runtime_csv="runtime_benchmark.csv",
    tabular_timing_csv="tabular_inference_timing.csv",
    gnn_timing_csv="gnn_inference_timing.csv",
    filename="Fig_Time_Improvement.png",
):
    """
    Plot log-scale average execution time per graph vs. |V| comparing classical exact algorithms
    against the proposed Tabular ML (feature extraction + prediction) and GNN methods
    (matching Fig. 3 of the reference papers).
    """
    if not os.path.exists(runtime_csv):
        print(f"Skipping {filename}: '{runtime_csv}' not found.")
        return

    df_rt = pd.read_csv(runtime_csv)
    rt_mean = df_rt.groupby("n", as_index=False).mean()

    plt.figure(figsize=(10, 5.5))
    plt.plot(
        rt_mean["n"],
        rt_mean["time_chromatic_exact"],
        marker="o",
        markersize=4,
        lw=2,
        label="Exact Chromatic Number (B&B)",
    )
    plt.plot(
        rt_mean["n"],
        rt_mean["time_clustering"],
        marker="s",
        markersize=4,
        lw=2,
        label="Clustering Coefficient (Exact)",
    )
    plt.plot(
        rt_mean["n"],
        rt_mean["time_triangles"],
        marker="^",
        markersize=4,
        lw=2,
        label="Number of Triangles (Exact)",
    )

    if os.path.exists(tabular_timing_csv):
        df_tab = pd.read_csv(tabular_timing_csv)
        merged_tab = pd.merge(rt_mean[["n", "time_features"]], df_tab, on="n", how="inner")
        total_tab_time = merged_tab["time_features"] + merged_tab["avg_pred_time_sec"]
        plt.plot(
            merged_tab["n"],
            total_tab_time,
            marker="d",
            markersize=4,
            lw=2,
            label="Proposed Tabular ML (Features + Prediction)",
        )
    else:
        plt.plot(
            rt_mean["n"],
            rt_mean["time_features"],
            marker="d",
            markersize=4,
            lw=2,
            label="Proposed Tabular ML (Feature Extraction)",
        )

    if os.path.exists(gnn_timing_csv):
        df_gnn = pd.read_csv(gnn_timing_csv)
        plt.plot(
            df_gnn["n"],
            df_gnn["avg_gnn_time_sec"],
            marker="x",
            markersize=5,
            lw=2,
            label="Proposed GIN (GNN Inference)",
        )

    plt.yscale("log")
    plt.title("Time Performance Comparison Across Graph Sizes", fontsize=13, fontweight="bold")
    plt.xlabel("Number of Vertices |V|", fontsize=11)
    plt.ylabel("Average Time (s) [Log Scale]", fontsize=11)
    plt.legend()
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()
    print(f"Saved {filename}")


def analyze_and_plot_rf():
    print("Loading dataset...")
    df = pd.read_csv("graph_properties_dataset.csv")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    # 0. Sample distribution and Time Improvement plots
    plot_sample_distribution(df, "Fig_Sample_Distribution.png")
    plot_time_improvement(
        "runtime_benchmark.csv",
        "tabular_inference_timing.csv",
        "gnn_inference_timing.csv",
        "Fig_Time_Improvement.png",
    )

    # Extract the 14 matrix-based feature names and 3 target arrays
    X_df = df.iloc[:, :14]
    feature_names = X_df.columns.tolist()
    X = X_df.values

    y_chromatic = df["chromatic_number"].values
    y_triangles = df["num_triangles"].values
    y_clustering = df["clustering_coeff"].values

    # Unified 80/20 train-test split
    (
        X_train,
        X_test,
        y_train_c,
        y_test_c,
        y_train_t,
        y_test_t,
        y_train_cl,
        y_test_cl,
    ) = train_test_split(
        X, y_chromatic, y_triangles, y_clustering, test_size=0.2, random_state=42
    )

    print("Training Random Forest models for plotting...")
    rf_chrom = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_chrom.fit(X_train, y_train_c)
    y_pred_c = rf_chrom.predict(X_test)

    rf_tri = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_tri.fit(X_train, y_train_t)
    y_pred_t = rf_tri.predict(X_test)

    rf_clust = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_clust.fit(X_train, y_train_cl)
    y_pred_cl = rf_clust.predict(X_test)

    # --- 1. Feature Importance Bar Plots ---
    def plot_importance(model, title, filename):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        sorted_features = np.array(feature_names)[indices]
        sorted_importances = importances[indices]

        plt.figure(figsize=(10, 6))
        sns.barplot(
            x=sorted_importances,
            y=sorted_features,
            hue=sorted_features,
            palette="viridis",
            legend=False,
        )
        plt.title(title, fontsize=14, fontweight="bold")
        plt.xlabel("Relative Importance", fontsize=12)
        plt.ylabel("Features", fontsize=12)
        plt.tight_layout()
        plt.savefig(filename, dpi=300)
        plt.close()
        print(f"Saved {filename}")

    plot_importance(
        rf_chrom,
        r"Feature Importance - Chromatic Number ($\chi$)",
        "Fig1_Importance_Chrom.png",
    )
    plot_importance(
        rf_tri,
        r"Feature Importance - Number of Triangles ($T$)",
        "Fig2_Importance_Triangles.png",
    )
    plot_importance(
        rf_clust,
        r"Feature Importance - Clustering Coefficient ($C$)",
        "Fig3_Importance_Clustering.png",
    )

    # --- 2. True vs. Predicted Scatter Plots ---
    def plot_scatter(y_true, y_pred, title, filename):
        plt.figure(figsize=(7, 6))
        plt.scatter(
            y_true, y_pred, alpha=0.3, color="royalblue", edgecolor="k", linewidth=0.5
        )
        plt.plot(
            [y_true.min(), y_true.max()],
            [y_true.min(), y_true.max()],
            "r--",
            lw=2,
            label="Ideal Fit",
        )
        plt.title(title, fontsize=14, fontweight="bold")
        plt.xlabel("True Values", fontsize=12)
        plt.ylabel("Predicted Values", fontsize=12)
        plt.legend()
        plt.grid(True, linestyle=":", alpha=0.7)
        plt.tight_layout()
        plt.savefig(filename, dpi=300)
        plt.close()
        print(f"Saved {filename}")

    plot_scatter(
        y_test_c,
        y_pred_c,
        "RF Prediction vs True: Chromatic Number",
        "Fig4_Scatter_RF_Chrom.png",
    )
    plot_scatter(
        y_test_t,
        y_pred_t,
        "RF Prediction vs True: Number of Triangles",
        "Fig5_Scatter_RF_Triangles.png",
    )
    plot_scatter(
        y_test_cl,
        y_pred_cl,
        "RF Prediction vs True: Clustering Coefficient",
        "Fig6_Scatter_RF_Clustering.png",
    )


if __name__ == "__main__":
    analyze_and_plot_rf()