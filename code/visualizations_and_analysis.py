import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor


def analyze_and_plot_rf():
    print("Loading dataset...")
    df = pd.read_csv("graph_properties_dataset.csv")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)

    # جدا کردن نام ویژگی‌ها برای رسم نمودار
    X_df = df.iloc[:, :16]
    feature_names = X_df.columns.tolist()
    X = X_df.values
    y_lambda = df["lambda_1"].values
    y_chromatic = df["chromatic_number"].values

    print("Training Random Forest models for plotting...")
    # آموزش برای مقدار ویژه
    X_train_l, X_test_l, y_train_l, y_test_l = train_test_split(
        X, y_lambda, test_size=0.2, random_state=42
    )
    rf_lambda = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_lambda.fit(X_train_l, y_train_l)
    y_pred_l = rf_lambda.predict(X_test_l)

    # آموزش برای عدد رنگی
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X, y_chromatic, test_size=0.2, random_state=42
    )
    rf_chrom = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_chrom.fit(X_train_c, y_train_c)
    y_pred_c = rf_chrom.predict(X_test_c)

    # --- 1. رسم نمودار اهمیت ویژگی‌ها (Feature Importance) ---
    def plot_importance(model, title, filename):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]

        plt.figure(figsize=(10, 6))
        sns.barplot(
            x=importances[indices],
            y=np.array(feature_names)[indices],
            palette="viridis",
        )
        plt.title(title, fontsize=14, fontweight="bold")
        plt.xlabel("Relative Importance", fontsize=12)
        plt.ylabel("Features", fontsize=12)
        plt.tight_layout()
        plt.savefig(filename, dpi=300)
        plt.show()

    plot_importance(
        rf_lambda,
        "Feature Importance - Largest Eigenvalue ($\lambda_1$)",
        "Fig1_Importance_Lambda.png",
    )
    plot_importance(
        rf_chrom,
        "Feature Importance - Chromatic Number ($\chi$)",
        "Fig2_Importance_Chrom.png",
    )

    # --- 2. رسم نمودار پراکندگی (True vs Predicted) ---
    def plot_scatter(y_true, y_pred, title, filename):
        plt.figure(figsize=(7, 6))
        plt.scatter(
            y_true, y_pred, alpha=0.3, color="royalblue", edgecolor="k", linewidth=0.5
        )
        # خط ایده‌آل Y = X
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
        plt.show()

    plot_scatter(
        y_test_l,
        y_pred_l,
        "RF Prediction vs True: Largest Eigenvalue",
        "Fig3_Scatter_RF_Lambda.png",
    )
    plot_scatter(
        y_test_c,
        y_pred_c,
        "RF Prediction vs True: Chromatic Number",
        "Fig4_Scatter_RF_Chrom.png",
    )


if __name__ == "__main__":
    analyze_and_plot_rf()
