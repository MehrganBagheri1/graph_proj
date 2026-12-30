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


def plot_time_improvement(timing_csv="timing_by_n.csv", filename="Fig_Time_Improvement.png"):
    """
    Log-scale time per graph vs. |V|, all measured by diagnostic_suite/timing_benchmark.py
    in one process, one graph at a time (single-graph latency).
    """
    if not os.path.exists(timing_csv):
        print(f"Skipping {filename}: run diagnostic_suite/timing_benchmark.py first.")
        return

    df = pd.read_csv(timing_csv)
    plt.figure(figsize=(10, 5.5))
    for column, label, marker in [
        ("exact_chromatic_s", "Exact Chromatic Number (B&B)", "o"),
        ("exact_clustering_s", "Clustering Coefficient (Exact)", "s"),
        ("exact_triangles_s", "Number of Triangles (Exact)", "^"),
        ("tabular_HGB_latency_s", "Tabular ML, HGB (features + 3 predictions)", "d"),
        ("gnn_GIN_latency_s", "GIN (inference)", "x"),
    ]:
        plt.plot(df["n"], df[column], marker=marker, markersize=4, lw=2, label=label)

    plt.yscale("log")
    plt.title("Time per Graph Across Graph Sizes", fontsize=13, fontweight="bold")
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
    plot_time_improvement()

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