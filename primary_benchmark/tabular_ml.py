import time
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from results_logger import save_results_to_excel


def load_and_clean_data(filepath="graph_properties_dataset.csv"):
    """
    Load the tabular dataset and remove any invalid/infinite entries.
    """
    print("Loading data...")
    df = pd.read_csv(filepath)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    initial_len = len(df)
    df.dropna(inplace=True)
    print(
        f"Data loaded. Dropped {initial_len - len(df)} invalid rows. Total valid"
        f" samples: {len(df)}"
    )
    return df


def get_classification_row(y_true, y_pred, y_prob, model_name, task_name):
    return {
        "Paradigm": "Tabular ML",
        "Model": model_name,
        "Task": task_name,
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "F-measure": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "MCC": round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "ROC Area": (
            round(float(roc_auc_score(y_true, y_prob)), 4)
            if y_prob is not None
            else None
        ),
    }


def get_regression_row(y_true, y_pred, model_name, target_name):
    corr, _ = pearsonr(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mean_y = np.mean(y_true)
    rae = (np.sum(np.abs(y_pred - y_true)) / np.sum(np.abs(mean_y - y_true))) * 100

    return {
        "Paradigm": "Tabular ML",
        "Model": model_name,
        "Target Property": target_name,
        "Correlation Coefficient": round(float(corr), 4),
        "RMSE": round(float(rmse), 4),
        "RAE (%)": round(float(rae), 4),
    }


def measure_inference_time_by_n(model, X_test, n_test, scaler=None):
    """
    Measure average per-graph prediction time grouped by vertex count n
    for the Time Improvement comparison figure.
    """
    records = []
    X_in = scaler.transform(X_test) if scaler is not None else X_test
    for n_val in sorted(np.unique(n_test)):
        mask = n_test == n_val
        X_sub = X_in[mask]
        t0 = time.perf_counter()
        _ = model.predict(X_sub)
        dt = (time.perf_counter() - t0) / len(X_sub)
        records.append({"n": int(n_val), "avg_pred_time_sec": dt})
    return pd.DataFrame(records)


def run_classifiers(X_train, X_test, y_train_bin, y_test_bin, task_name):
    """
    Train and evaluate Weka-equivalent + modern classifiers on a binary task.
    """
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    models = [
        ("Naive Bayes", GaussianNB(), True),
        ("Decision Stump", DecisionTreeClassifier(max_depth=1, random_state=42), False),
        ("Decision Tree (J48)", DecisionTreeClassifier(random_state=42), False),
        (
            "Random Forest",
            RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            False,
        ),
        (
            "HistGradientBoosting",
            HistGradientBoostingClassifier(random_state=42),
            False,
        ),
        ("KNN (IBk)", KNeighborsClassifier(n_neighbors=5, n_jobs=-1), True),
        (
            "Logistic Regression",
            LogisticRegression(max_iter=1000, random_state=42),
            True,
        ),
        (
            "Linear SVM (SMO eq.)",
            CalibratedClassifierCV(LinearSVC(random_state=42), cv=3),
            True,
        ),
        (
            "Multilayer Perceptron (MLP)",
            MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=200,
                early_stopping=True,
                batch_size=256,
                random_state=42,
            ),
            True,
        ),
    ]

    rows = []
    print(f"\nRunning classifiers for task: {task_name}...")
    for name, clf, use_scaled in models:
        Xtr = X_train_sc if use_scaled else X_train
        Xte = X_test_sc if use_scaled else X_test

        clf.fit(Xtr, y_train_bin)
        y_pred = clf.predict(Xte)
        y_prob = clf.predict_proba(Xte)[:, 1] if hasattr(clf, "predict_proba") else None
        rows.append(get_classification_row(y_test_bin, y_pred, y_prob, name, task_name))

    return rows


def run_regressors(X_train, X_test, y_train, y_test, target_name, n_test=None):
    """
    Train and evaluate Weka-equivalent + modern regressors on a continuous target.
    Returns (rows, best_rf_timing_df).
    """
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    models = [
        ("Simple Linear Regression", LinearRegression(), True),
        ("Decision Stump", DecisionTreeRegressor(max_depth=1, random_state=42), False),
        ("Decision Tree (REP/Random)", DecisionTreeRegressor(random_state=42), False),
        (
            "Random Forest",
            RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            False,
        ),
        (
            "HistGradientBoosting (M5P eq.)",
            HistGradientBoostingRegressor(random_state=42),
            False,
        ),
        ("KNN (IBk)", KNeighborsRegressor(n_neighbors=5, n_jobs=-1), True),
        (
            "Multilayer Perceptron (MLP)",
            TransformedTargetRegressor(
                regressor=MLPRegressor(
                    hidden_layer_sizes=(64, 32),
                    max_iter=200,
                    early_stopping=True,
                    batch_size=256,
                    random_state=42,
                ),
                transformer=StandardScaler(),
            ),
            True,
        ),
    ]

    rows = []
    timing_df = None
    print(f"\nRunning regressors for target: {target_name}...")
    for name, reg, use_scaled in models:
        Xtr = X_train_sc if use_scaled else X_train
        Xte = X_test_sc if use_scaled else X_test

        reg.fit(Xtr, y_train)
        y_pred = reg.predict(Xte)
        rows.append(get_regression_row(y_test, y_pred, name, target_name))

        if n_test is not None and name == "HistGradientBoosting (M5P eq.)":
            timing_df = measure_inference_time_by_n(reg, X_test, n_test)

    return rows, timing_df


def phase2_tabular_ml():
    df = load_and_clean_data()

    # 14 matrix-based features from the reference papers
    X = df.iloc[:, :14].values
    n_vals = df["n"].values
    y_chromatic = df["chromatic_number"].values
    y_triangles = df["num_triangles"].values
    y_clustering = df["clustering_coeff"].values

    # Unified 80/20 split (random_state=42) matching gnn_model.py
    (
        X_train,
        X_test,
        n_train,
        n_test,
        y_train_c,
        y_test_c,
        y_train_t,
        y_test_t,
        y_train_cl,
        y_test_cl,
    ) = train_test_split(
        X, n_vals, y_chromatic, y_triangles, y_clustering, test_size=0.2, random_state=42
    )

    cls_rows = []
    reg_rows = []

    # --- TASK 1: BINARY CLASSIFICATION ---
    yc_train_bin = (y_train_c > 2).astype(int)
    yc_test_bin = (y_test_c > 2).astype(int)
    cls_rows.extend(
        run_classifiers(X_train, X_test, yc_train_bin, yc_test_bin, "Chromatic > 2")
    )

    yt_train_bin = (y_train_t > 0).astype(int)
    yt_test_bin = (y_test_t > 0).astype(int)
    cls_rows.extend(
        run_classifiers(X_train, X_test, yt_train_bin, yt_test_bin, "Triangles > 0")
    )

    # --- TASK 2: REGRESSION (All Instances & Two-Stage Filtered) ---
    rows_c_all, timing_df = run_regressors(
        X_train, X_test, y_train_c, y_test_c, "Chromatic Number (All Instances)", n_test=n_test
    )
    reg_rows.extend(rows_c_all)
    if timing_df is not None:
        timing_df.to_csv("tabular_inference_timing.csv", index=False)

    mask_tr_c = yc_train_bin == 1
    mask_te_c = yc_test_bin == 1
    rows_c_filt, _ = run_regressors(
        X_train[mask_tr_c],
        X_test[mask_te_c],
        y_train_c[mask_tr_c],
        y_test_c[mask_te_c],
        "Chromatic Number (Filtered > 2)",
    )
    reg_rows.extend(rows_c_filt)

    rows_t_all, _ = run_regressors(
        X_train, X_test, y_train_t, y_test_t, "Number of Triangles (All Instances)"
    )
    reg_rows.extend(rows_t_all)

    mask_tr_t = yt_train_bin == 1
    mask_te_t = yt_test_bin == 1
    rows_t_filt, _ = run_regressors(
        X_train[mask_tr_t],
        X_test[mask_te_t],
        y_train_t[mask_tr_t],
        y_test_t[mask_te_t],
        "Number of Triangles (Filtered > 0)",
    )
    reg_rows.extend(rows_t_filt)

    rows_cl_all, _ = run_regressors(
        X_train,
        X_test,
        y_train_cl,
        y_test_cl,
        "Clustering Coefficient (All Instances)",
    )
    reg_rows.extend(rows_cl_all)

    print("\n" + "=" * 90)
    print("TABULAR ML - CLASSIFICATION SUMMARY TABLE")
    print("=" * 90)
    print(pd.DataFrame(cls_rows).to_string(index=False))

    print("\n" + "=" * 90)
    print("TABULAR ML - REGRESSION SUMMARY TABLE")
    print("=" * 90)
    print(pd.DataFrame(reg_rows).to_string(index=False))

    save_results_to_excel(new_cls_rows=cls_rows, new_reg_rows=reg_rows)


if __name__ == "__main__":
    phase2_tabular_ml()