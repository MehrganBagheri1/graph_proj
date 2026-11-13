import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    mean_squared_error,
    mean_absolute_error,
)
from scipy.stats import pearsonr


def load_and_clean_data(filepath="graph_properties_dataset.csv"):
    print("Loading data...")
    df = pd.read_csv(filepath)

    # پیش‌پردازش: جایگزینی بی‌نهایت‌ها با NaN و سپس حذف سطرهای دارای NaN
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    initial_len = len(df)
    df.dropna(inplace=True)
    print(
        f"Data cleaned. Dropped {initial_len - len(df)} invalid rows. Total valid samples: {len(df)}"
    )

    return df


def classification_metrics(y_true, y_pred, y_prob, model_name):
    print(f"\n--- Binary Classification Results: {model_name} ---")
    print(f"Accuracy:  {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"F-measure: {f1_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"MCC:       {matthews_corrcoef(y_true, y_pred):.4f}")
    if y_prob is not None:
        print(f"ROC Area:  {roc_auc_score(y_true, y_prob):.4f}")


def regression_metrics(y_true, y_pred, model_name):
    # محاسبه Correlation Coefficient
    corr, _ = pearsonr(y_true, y_pred)

    # محاسبه RMSE
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # محاسبه Relative Absolute Error (RAE)
    mean_y = np.mean(y_true)
    rae = (np.sum(np.abs(y_pred - y_true)) / np.sum(np.abs(mean_y - y_true))) * 100

    print(f"\n--- Regression Results: {model_name} ---")
    print(f"Correlation Coefficient: {corr:.4f}")
    print(f"Root Mean Squared Error: {rmse:.4f}")
    print(f"Relative Absolute Error: {rae:.4f}%")


def phase2_tabular_ml():
    df = load_and_clean_data()

    # جدا کردن ویژگی‌ها (Features) و مقادیر هدف (Targets)
    X = df.iloc[:, :16].values
    y_lambda = df["lambda_1"].values
    y_chromatic = df["chromatic_number"].values

    print("\n" + "=" * 50)
    print("TASK 1: CHROMATIC NUMBER (> 2) BINARY CLASSIFICATION")
    print("=" * 50)

    y_chrom_binary = (y_chromatic > 2).astype(int)

    # اصلاحیه: y_chromatic هم همزمان با بقیه تقسیم می‌شود تا ابعاد به هم نریزد
    Xc_train, Xc_test, yc_train, yc_test, y_chrom_train, y_chrom_test = (
        train_test_split(X, y_chrom_binary, y_chromatic, test_size=0.2, random_state=42)
    )

    # 1. مدل J48 (Decision Tree)
    dt_clf = DecisionTreeClassifier(random_state=42)
    dt_clf.fit(Xc_train, yc_train)
    classification_metrics(
        yc_test,
        dt_clf.predict(Xc_test),
        dt_clf.predict_proba(Xc_test)[:, 1],
        "Decision Tree (J48 equivalent)",
    )

    # 2. مدل Random Forest
    rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_clf.fit(Xc_train, yc_train)
    classification_metrics(
        yc_test,
        rf_clf.predict(Xc_test),
        rf_clf.predict_proba(Xc_test)[:, 1],
        "Random Forest",
    )

    print("\n" + "=" * 50)
    print("TASK 2: PREDICTING EXACT VALUES (REGRESSION)")
    print("=" * 50)

    # --- پیش‌بینی بزرگترین مقدار ویژه (Lambda_1) ---
    X_train_l, X_test_l, y_train_l, y_test_l = train_test_split(
        X, y_lambda, test_size=0.2, random_state=42
    )
    rf_reg_lambda = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_reg_lambda.fit(X_train_l, y_train_l)
    print("\nTARGET: LARGEST EIGENVALUE (Lambda_1)")
    regression_metrics(
        y_test_l, rf_reg_lambda.predict(X_test_l), "Random Forest Regressor"
    )

    # --- پیش‌بینی دقیق عدد رنگی (Chromatic Number) ---
    # حالا ابعاد کاملاً با هم می‌خوانند
    mask_train = yc_train == 1
    mask_test = yc_test == 1

    rf_reg_chrom = RandomForestRegressor(n_estimators=100, random_state=42)
    # استفاده از y_chrom_train به جای کل y_chromatic
    rf_reg_chrom.fit(Xc_train[mask_train], y_chrom_train[mask_train])

    print("\nTARGET: CHROMATIC NUMBER (For instances > 2)")
    # استفاده از y_chrom_test برای ارزیابی
    regression_metrics(
        y_chrom_test[mask_test],
        rf_reg_chrom.predict(Xc_test[mask_test]),
        "Random Forest Regressor",
    )


if __name__ == "__main__":
    phase2_tabular_ml()
