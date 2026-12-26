import time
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
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
from torch.nn import BatchNorm1d, Linear, ReLU, Sequential
from torch.optim import Adam
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, global_add_pool

from results_logger import save_results_to_excel


# 1. Multi-Task GIN Architecture (3 Regression + 2 Binary Classification outputs)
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
        # Outputs: [chromatic_number, num_triangles, clustering_coeff, logit(chrom>2), logit(tri>0)]
        self.lin2 = Linear(hidden_dim // 2, 5)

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
        has_triangles = 1.0 if item["num_triangles"] > 0 else 0.0
        y = torch.tensor(
            [
                [
                    item["chromatic_number"],
                    item["num_triangles"],
                    item["clustering_coeff"],
                    is_chrom_gt2,
                    has_triangles,
                ]
            ],
            dtype=torch.float,
        )
        dataset.append(Data(x=x, edge_index=edge_index, y=y, n_nodes=item["n"]))

    print(f"Loaded {len(dataset)} graphs successfully.")
    return dataset


def get_gnn_classification_row(y_true, y_pred, y_prob, model_name, task_name):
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

    # Unified 80/20 train-test split (random_state=42) matching tabular_ml.py
    train_val_dataset, test_dataset = train_test_split(
        dataset, test_size=0.2, random_state=42
    )
    # 90/10 split of training pool into train and validation for proper checkpointing
    train_dataset, val_dataset = train_test_split(
        train_val_dataset, test_size=0.1, random_state=42
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Fit target scaler strictly on training targets
    train_y_reg = np.vstack([d.y[:, :3].numpy() for d in train_dataset])
    target_scaler = StandardScaler()
    target_scaler.fit(train_y_reg)
    mean_t = torch.tensor(target_scaler.mean_, dtype=torch.float, device=device)
    scale_t = torch.tensor(target_scaler.scale_, dtype=torch.float, device=device)

    model = GINPredictor(hidden_dim=64).to(device)
    optimizer = Adam(model.parameters(), lr=0.005)

    mse_criterion = torch.nn.MSELoss()
    bce_criterion = torch.nn.BCEWithLogitsLoss()

    print(f"\nStarting Multi-Task GNN training on {device} for {epochs} epochs...")
    train_loss_history = []
    val_loss_history = []
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for data in train_loader:
            data = data.to(device)
            optimizer.zero_grad()
            out = model(data.x, data.edge_index, data.batch)

            y_reg_scaled = (data.y[:, :3] - mean_t) / scale_t
            loss_reg = mse_criterion(out[:, :3], y_reg_scaled)
            loss_cls = bce_criterion(out[:, 3:], data.y[:, 3:])
            loss = loss_reg + loss_cls

            loss.backward()
            optimizer.step()
            total_loss += loss.item() * data.num_graphs

        avg_train_loss = total_loss / len(train_dataset)
        train_loss_history.append(avg_train_loss)

        # Validation pass
        model.eval()
        val_total_loss = 0.0
        with torch.no_grad():
            for data in val_loader:
                data = data.to(device)
                out = model(data.x, data.edge_index, data.batch)
                y_reg_scaled = (data.y[:, :3] - mean_t) / scale_t
                loss_reg = mse_criterion(out[:, :3], y_reg_scaled)
                loss_cls = bce_criterion(out[:, 3:], data.y[:, 3:])
                val_total_loss += (loss_reg + loss_cls).item() * data.num_graphs

        avg_val_loss = val_total_loss / len(val_dataset)
        val_loss_history.append(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "best_gnn_model.pt")

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:03d}/{epochs:03d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}"
            )

    # Plot training & validation loss convergence curves
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, epochs + 1), train_loss_history, color="darkorange", lw=2, label="Train Loss")
    plt.plot(range(1, epochs + 1), val_loss_history, color="royalblue", lw=2, linestyle="--", label="Validation Loss")
    plt.title(
        "Multi-Task GNN Training & Validation Loss Convergence", fontsize=13, fontweight="bold"
    )
    plt.xlabel("Epochs", fontsize=12)
    plt.ylabel("Combined Loss (Scaled MSE + BCE)", fontsize=12)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("Fig7_GNN_Loss_Curve.png", dpi=300)
    plt.close()

    # Load best validation checkpoint and evaluate on the unified test set
    model.load_state_dict(torch.load("best_gnn_model.pt", weights_only=True))
    model.eval()

    preds_chrom, targets_chrom = [], []
    preds_tri, targets_tri = [], []
    preds_clust, targets_clust = [], []

    probs_c_cls, preds_c_cls, targets_c_cls = [], [], []
    probs_t_cls, preds_t_cls, targets_t_cls = [], [], []

    with torch.no_grad():
        for data in test_loader:
            data = data.to(device)
            out = model(data.x, data.edge_index, data.batch)

            pred_reg_orig = out[:, :3] * scale_t + mean_t

            preds_chrom.extend(pred_reg_orig[:, 0].cpu().numpy())
            targets_chrom.extend(data.y[:, 0].cpu().numpy())

            preds_tri.extend(pred_reg_orig[:, 1].cpu().numpy())
            targets_tri.extend(data.y[:, 1].cpu().numpy())

            preds_clust.extend(pred_reg_orig[:, 2].cpu().numpy())
            targets_clust.extend(data.y[:, 2].cpu().numpy())

            probs_c = torch.sigmoid(out[:, 3]).cpu().numpy()
            probs_c_cls.extend(probs_c)
            preds_c_cls.extend((probs_c >= 0.5).astype(int))
            targets_c_cls.extend(data.y[:, 3].cpu().numpy().astype(int))

            probs_t = torch.sigmoid(out[:, 4]).cpu().numpy()
            probs_t_cls.extend(probs_t)
            preds_t_cls.extend((probs_t >= 0.5).astype(int))
            targets_t_cls.extend(data.y[:, 4].cpu().numpy().astype(int))

    # Measure per-graph GNN inference time grouped by n (on CPU/GPU)
    timing_records = []
    by_n = {}
    for d in test_dataset:
        by_n.setdefault(int(d.n_nodes), []).append(d)
    with torch.no_grad():
        for n_val in sorted(by_n.keys()):
            loader_n = DataLoader(by_n[n_val], batch_size=len(by_n[n_val]), shuffle=False)
            batch_data = next(iter(loader_n)).to(device)
            t0 = time.perf_counter()
            _ = model(batch_data.x, batch_data.edge_index, batch_data.batch)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / len(by_n[n_val])
            timing_records.append({"n": n_val, "avg_gnn_time_sec": dt})
    pd.DataFrame(timing_records).to_csv("gnn_inference_timing.csv", index=False)

    cls_rows = [
        get_gnn_classification_row(
            targets_c_cls,
            preds_c_cls,
            probs_c_cls,
            "GIN Multi-Task Classifier",
            "Chromatic > 2",
        ),
        get_gnn_classification_row(
            targets_t_cls,
            preds_t_cls,
            probs_t_cls,
            "GIN Multi-Task Classifier",
            "Triangles > 0",
        ),
    ]

    targets_chrom_arr = np.array(targets_chrom)
    preds_chrom_arr = np.array(preds_chrom)
    mask_c_gt2 = targets_chrom_arr > 2

    targets_tri_arr = np.array(targets_tri)
    preds_tri_arr = np.array(preds_tri)
    mask_t_gt0 = targets_tri_arr > 0

    reg_rows = [
        get_gnn_regression_row(
            targets_chrom,
            preds_chrom,
            "GIN Multi-Task Regressor",
            "Chromatic Number (All Instances)",
        ),
        get_gnn_regression_row(
            targets_chrom_arr[mask_c_gt2],
            preds_chrom_arr[mask_c_gt2],
            "GIN Multi-Task Regressor",
            "Chromatic Number (Filtered > 2)",
        ),
        get_gnn_regression_row(
            targets_tri,
            preds_tri,
            "GIN Multi-Task Regressor",
            "Number of Triangles (All Instances)",
        ),
        get_gnn_regression_row(
            targets_tri_arr[mask_t_gt0],
            preds_tri_arr[mask_t_gt0],
            "GIN Multi-Task Regressor",
            "Number of Triangles (Filtered > 0)",
        ),
        get_gnn_regression_row(
            targets_clust,
            preds_clust,
            "GIN Multi-Task Regressor",
            "Clustering Coefficient (All Instances)",
        ),
    ]

    print("\n" + "=" * 80)
    print("GNN - CLASSIFICATION SUMMARY TABLE")
    print("=" * 80)
    print(pd.DataFrame(cls_rows).to_string(index=False))

    print("\n" + "=" * 80)
    print("GNN - REGRESSION SUMMARY TABLE")
    print("=" * 80)
    print(pd.DataFrame(reg_rows).to_string(index=False))

    save_results_to_excel(new_cls_rows=cls_rows, new_reg_rows=reg_rows)


if __name__ == "__main__":
    train_full_scale_gnn(epochs=150, batch_size=128)