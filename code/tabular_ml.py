import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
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
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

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


def get_classification_row(y_true, y_pred, y_prob, model_name, task_name="Chromatic > 2"):
	"""
	Compute binary classification metrics and return a structured dictionary row.
	"""
	return {
		"Paradigm": "Tabular ML",
		"Model": model_name,
		"Task": task_name,
		"Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
		"Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
		"Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
		"F-measure": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
		"MCC": round(float(matthews_corrcoef(y_true, y_pred)), 4),
		"ROC Area": round(float(roc_auc_score(y_true, y_prob)), 4) if y_prob is not None else None,
	}


def get_regression_row(y_true, y_pred, model_name, target_name):
	"""
	Compute regression metrics (Correlation, RMSE, RAE) and return a structured dictionary row.
	"""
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


def phase2_tabular_ml():
	df = load_and_clean_data()

	X = df.iloc[:, :16].values
	y_lambda = df["lambda_1"].values
	y_chromatic = df["chromatic_number"].values

	# Split dataset with random_state=42 to match the exact train/test split used in GNN
	(
		X_train,
		X_test,
		y_train_l,
		y_test_l,
		y_train_c,
		y_test_c,
	) = train_test_split(X, y_lambda, y_chromatic, test_size=0.2, random_state=42)

	cls_rows = []
	reg_rows = []

	# --- TASK 1: CHROMATIC NUMBER (> 2) BINARY CLASSIFICATION ---
	yc_train_bin = (y_train_c > 2).astype(int)
	yc_test_bin = (y_test_c > 2).astype(int)

	# 1. Decision Tree (equivalent to J48 in Weka)
	dt_clf = DecisionTreeClassifier(random_state=42)
	dt_clf.fit(X_train, yc_train_bin)
	cls_rows.append(
		get_classification_row(
			yc_test_bin,
			dt_clf.predict(X_test),
			dt_clf.predict_proba(X_test)[:, 1],
			"Decision Tree (J48)",
		)
	)

	# 2. Random Forest Classifier
	rf_clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
	rf_clf.fit(X_train, yc_train_bin)
	cls_rows.append(
		get_classification_row(
			yc_test_bin,
			rf_clf.predict(X_test),
			rf_clf.predict_proba(X_test)[:, 1],
			"Random Forest Classifier",
		)
	)

	# 3. Logistic Regression
	scaler = StandardScaler()
	X_train_scaled = scaler.fit_transform(X_train)
	X_test_scaled = scaler.transform(X_test)
	lr_clf = LogisticRegression(max_iter=1000, random_state=42)
	lr_clf.fit(X_train_scaled, yc_train_bin)
	cls_rows.append(
		get_classification_row(
			yc_test_bin,
			lr_clf.predict(X_test_scaled),
			lr_clf.predict_proba(X_test_scaled)[:, 1],
			"Logistic Regression",
		)
	)

	# --- TASK 2: PREDICTING EXACT VALUES (REGRESSION) ---
	# 1. Largest Eigenvalue (Lambda_1)
	rf_reg_lambda = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
	rf_reg_lambda.fit(X_train, y_train_l)
	reg_rows.append(
		get_regression_row(
			y_test_l,
			rf_reg_lambda.predict(X_test),
			"Random Forest Regressor",
			"Largest Eigenvalue (Lambda_1)",
		)
	)

	# 2. Chromatic Number (All Instances)
	rf_reg_chrom_all = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
	rf_reg_chrom_all.fit(X_train, y_train_c)
	reg_rows.append(
		get_regression_row(
			y_test_c,
			rf_reg_chrom_all.predict(X_test),
			"Random Forest Regressor",
			"Chromatic Number (All Instances)",
		)
	)

	# 3. Chromatic Number (Filtered Instances > 2)
	mask_train = yc_train_bin == 1
	mask_test = yc_test_bin == 1
	rf_reg_chrom_gt2 = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
	rf_reg_chrom_gt2.fit(X_train[mask_train], y_train_c[mask_train])
	reg_rows.append(
		get_regression_row(
			y_test_c[mask_test],
			rf_reg_chrom_gt2.predict(X_test[mask_test]),
			"Random Forest Regressor (Two-Stage)",
			"Chromatic Number (Filtered > 2)",
		)
	)

	# Print clean tables in terminal
	print("\n" + "=" * 80)
	print("TABULAR ML - CLASSIFICATION SUMMARY TABLE")
	print("=" * 80)
	print(pd.DataFrame(cls_rows).to_string(index=False))

	print("\n" + "=" * 80)
	print("TABULAR ML - REGRESSION SUMMARY TABLE")
	print("=" * 80)
	print(pd.DataFrame(reg_rows).to_string(index=False))

	# Save to styled Excel workbook
	save_results_to_excel(new_cls_rows=cls_rows, new_reg_rows=reg_rows)


if __name__ == "__main__":
	phase2_tabular_ml()