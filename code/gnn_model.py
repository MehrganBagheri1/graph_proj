import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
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
import torch
import torch.nn.functional as F
from torch.nn import BatchNorm1d, Linear, ReLU, Sequential
from torch.optim import Adam
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, global_add_pool

from results_logger import save_results_to_excel


# 1. Graph Isomorphism Network (GIN) Architecture (Multi-Task: Regression + Classification)
class GINPredictor(torch.nn.Module):

	def __init__(self, hidden_dim=64):
		super(GINPredictor, self).__init__()

		nn1 = Sequential(
			Linear(1, hidden_dim),
			BatchNorm1d(hidden_dim),
			ReLU(),
			Linear(hidden_dim, hidden_dim),
		)
		self.conv1 = GINConv(nn1, train_eps=True)

		nn2 = Sequential(
			Linear(hidden_dim, hidden_dim),
			BatchNorm1d(hidden_dim),
			ReLU(),
			Linear(hidden_dim, hidden_dim),
		)
		self.conv2 = GINConv(nn2, train_eps=True)

		nn3 = Sequential(
			Linear(hidden_dim, hidden_dim),
			BatchNorm1d(hidden_dim),
			ReLU(),
			Linear(hidden_dim, hidden_dim),
		)
		self.conv3 = GINConv(nn3, train_eps=True)

		self.lin1 = Linear(hidden_dim, hidden_dim // 2)
		self.lin2 = Linear(hidden_dim // 2, 3)

	def forward(self, x, edge_index, batch):
		x = F.relu(self.conv1(x, edge_index))
		x = F.relu(self.conv2(x, edge_index))
		x = self.conv3(x, edge_index)

		x = global_add_pool(x, batch)

		x = F.relu(self.lin1(x))
		x = self.lin2(x)
		return x


# 2. Load unified graphs saved during dataset generation
def load_pyg_data(filepath="unified_graphs.pt"):
	print(f"Loading unified graph dataset from '{filepath}'...")
	raw_graphs = torch.load(filepath, weights_only=True)
	dataset = []

	for item in raw_graphs:
		x = torch.ones((item["n"], 1), dtype=torch.float)
		edge_index = item["edge_index"]
		is_chrom_gt2 = 1.0 if item["chromatic_number"] > 2 else 0.0
		y = torch.tensor(
			[[item["lambda_1"], item["chromatic_number"], is_chrom_gt2]],
			dtype=torch.float,
		)
		dataset.append(Data(x=x, edge_index=edge_index, y=y))

	print(f"Loaded {len(dataset)} graphs successfully.")
	return dataset


def get_gnn_classification_row(y_true, y_pred, y_prob, model_name, task_name="Chromatic > 2"):
	return {
		"Paradigm": "Graph Neural Network",
		"Model": model_name,
		"Task": task_name,
		"Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
		"Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
		"Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
		"F-measure": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
		"MCC": round(float(matthews_corrcoef(y_true, y_pred)), 4),
		"ROC Area": round(float(roc_auc_score(y_true, y_prob)), 4),
	}


def get_gnn_regression_row(y_true, y_pred, model_name, target_name):
	y_true = np.array(y_true)
	y_pred = np.array(y_pred)

	corr, _ = pearsonr(y_true, y_pred)
	rmse = np.sqrt(mean_squared_error(y_true, y_pred))
	mean_y = np.mean(y_true)
	rae = (np.sum(np.abs(y_pred - y_true)) / np.sum(np.abs(mean_y - y_true))) * 100

	return {
		"Paradigm": "Graph Neural Network",
		"Model": model_name,
		"Target Property": target_name,
		"Correlation Coefficient": round(float(corr), 4),
		"RMSE": round(float(rmse), 4),
		"RAE (%)": round(float(rae), 4),
	}


def train_full_scale_gnn(epochs=150, batch_size=128):
	torch.manual_seed(42)
	np.random.seed(42)

	dataset = load_pyg_data("unified_graphs.pt")

	# Use the exact same 80/20 split (random_state=42) as tabular_ml.py
	train_dataset, test_dataset = train_test_split(
		dataset, test_size=0.2, random_state=42
	)

	train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
	test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	model = GINPredictor(hidden_dim=64).to(device)
	optimizer = Adam(model.parameters(), lr=0.005)

	mse_criterion = torch.nn.MSELoss()
	bce_criterion = torch.nn.BCEWithLogitsLoss()

	print(f"\nStarting Multi-Task GNN training on {device} for {epochs} epochs...")
	loss_history = []
	best_loss = float("inf")

	for epoch in range(1, epochs + 1):
		model.train()
		total_loss = 0
		for data in train_loader:
			data = data.to(device)
			optimizer.zero_grad()
			out = model(data.x, data.edge_index, data.batch)

			loss_reg = mse_criterion(out[:, :2], data.y[:, :2])
			loss_cls = bce_criterion(out[:, 2], data.y[:, 2])
			loss = loss_reg + loss_cls

			loss.backward()
			optimizer.step()
			total_loss += loss.item() * data.num_graphs

		avg_loss = total_loss / len(train_dataset)
		loss_history.append(avg_loss)

		if avg_loss < best_loss:
			best_loss = avg_loss
			torch.save(model.state_dict(), "best_gnn_model.pt")

		if epoch % 10 == 0 or epoch == 1:
			print(f"Epoch {epoch:03d}/{epochs:03d}, Combined Loss: {avg_loss:.4f}")

	# Plot training loss convergence curve
	plt.figure(figsize=(8, 5))
	plt.plot(range(1, epochs + 1), loss_history, color="darkorange", lw=2)
	plt.title("Multi-Task GNN Training Loss Convergence", fontsize=14, fontweight="bold")
	plt.xlabel("Epochs", fontsize=12)
	plt.ylabel("Combined Loss (MSE + BCE)", fontsize=12)
	plt.grid(True, linestyle="--", alpha=0.6)
	plt.tight_layout()
	plt.savefig("Fig5_GNN_Loss_Curve.png", dpi=300)
	plt.show()

	# Load best checkpoint and evaluate on the unified test set
	model.load_state_dict(torch.load("best_gnn_model.pt", weights_only=True))
	model.eval()

	preds_lambda, targets_lambda = [], []
	preds_chrom, targets_chrom = [], []
	probs_cls, preds_cls, targets_cls = [], [], []

	with torch.no_grad():
		for data in test_loader:
			data = data.to(device)
			out = model(data.x, data.edge_index, data.batch)

			preds_lambda.extend(out[:, 0].cpu().numpy())
			targets_lambda.extend(data.y[:, 0].cpu().numpy())
			preds_chrom.extend(out[:, 1].cpu().numpy())
			targets_chrom.extend(data.y[:, 1].cpu().numpy())

			probs = torch.sigmoid(out[:, 2]).cpu().numpy()
			probs_cls.extend(probs)
			preds_cls.extend((probs >= 0.5).astype(int))
			targets_cls.extend(data.y[:, 2].cpu().numpy().astype(int))

	cls_rows = [
		get_gnn_classification_row(
			targets_cls, preds_cls, probs_cls, "GIN Multi-Task Classifier"
		)
	]

	targets_chrom_arr = np.array(targets_chrom)
	preds_chrom_arr = np.array(preds_chrom)
	mask_gt2 = targets_chrom_arr > 2

	reg_rows = [
		get_gnn_regression_row(
			targets_lambda,
			preds_lambda,
			"GIN Multi-Task Regressor",
			"Largest Eigenvalue (Lambda_1)",
		),
		get_gnn_regression_row(
			targets_chrom,
			preds_chrom,
			"GIN Multi-Task Regressor",
			"Chromatic Number (All Instances)",
		),
		get_gnn_regression_row(
			targets_chrom_arr[mask_gt2],
			preds_chrom_arr[mask_gt2],
			"GIN Multi-Task Regressor",
			"Chromatic Number (Filtered > 2)",
		),
	]

	# Print clean tables in terminal
	print("\n" + "=" * 80)
	print("GNN - CLASSIFICATION SUMMARY TABLE")
	print("=" * 80)
	print(pd.DataFrame(cls_rows).to_string(index=False))

	print("\n" + "=" * 80)
	print("GNN - REGRESSION SUMMARY TABLE")
	print("=" * 80)
	print(pd.DataFrame(reg_rows).to_string(index=False))

	# Save to styled Excel workbook alongside Tabular ML results
	save_results_to_excel(new_cls_rows=cls_rows, new_reg_rows=reg_rows)


if __name__ == "__main__":
	train_full_scale_gnn(epochs=150, batch_size=128)