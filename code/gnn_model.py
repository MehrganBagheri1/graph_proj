import torch
import torch.nn.functional as F
from torch.nn import Linear, Sequential, BatchNorm1d, ReLU
from torch_geometric.nn import GINConv, global_add_pool
from torch_geometric.data import Data, DataLoader
import networkx as nx
import numpy as np
import random
from tqdm import tqdm
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
from torch.optim import Adam
from torch_geometric.loader import DataLoader
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr


# 1. تعریف معماری شبکه عصبی گرافی (GIN)
class GINPredictor(torch.nn.Module):
    def __init__(self, hidden_dim=64):
        super(GINPredictor, self).__init__()

        # لایه‌های GIN با شبکه‌های MLP داخلی برای قدرت بازنمایی حداکثری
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

        # لایه خروجی برای پیش‌بینی دو مقدار (مقدار ویژه و عدد رنگی)
        self.lin1 = Linear(hidden_dim, hidden_dim // 2)
        self.lin2 = Linear(hidden_dim // 2, 2)

    def forward(self, x, edge_index, batch):
        # انتشار پیام در گراف
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        x = self.conv3(x, edge_index)

        # تجمیع ویژگی‌های تمام رئوس به یک بردار واحد برای کل گراف
        x = global_add_pool(x, batch)

        # شبکه تمام‌متصل نهایی
        x = F.relu(self.lin1(x))
        x = self.lin2(x)
        return x


# 2. تولید گراف با فرمت PyTorch Geometric
def generate_pyg_data(num_samples=10000, min_n=4, max_n=50):
    dataset = []
    print(f"Generating {num_samples} graphs for GNN...")

    for _ in tqdm(range(num_samples)):
        n = random.randint(min_n, max_n)
        threshold = random.uniform(0.1, 0.9)

        rand_matrix = np.random.rand(n, n)
        A = np.zeros((n, n), dtype=int)
        lower_indices = np.tril_indices(n, -1)
        A[lower_indices] = (rand_matrix[lower_indices] > threshold).astype(int)
        A = A + A.T

        # استخراج لیست یال‌ها برای PyTorch Geometric
        edge_index = torch.tensor(np.array(np.nonzero(A)), dtype=torch.long)

        # ویژگی اولیه هر رأس (به سادگی عدد 1 را به عنوان ویژگی اولیه می‌دهیم)
        x = torch.ones((n, 1), dtype=torch.float)

        # محاسبه مقادیر هدف
        eigenvalues = np.linalg.eigvalsh(A)
        lambda_1 = float(np.max(eigenvalues)) if n > 0 else 0.0

        G = nx.from_numpy_array(A)
        try:
            colors = nx.coloring.greedy_color(G, strategy="DSATUR")
            chromatic = max(colors.values()) + 1 if colors else 0
        except:
            chromatic = 0

        y = torch.tensor([[lambda_1, chromatic]], dtype=torch.float)

        data = Data(x=x, edge_index=edge_index, y=y)
        dataset.append(data)

    return dataset


def train_full_scale_gnn(num_samples=50000, epochs=150, batch_size=128):
    # تولید داده‌ها (این بار در مقیاس کامل 50 هزارتایی)
    dataset = generate_pyg_data(num_samples=num_samples)

    train_size = int(0.8 * len(dataset))
    train_dataset = dataset[:train_size]
    test_dataset = dataset[train_size:]

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GINPredictor().to(device)
    optimizer = Adam(
        model.parameters(), lr=0.005
    )  # لرنینگ ریت کمی کمتر برای همگرایی بهتر
    criterion = torch.nn.MSELoss()

    print(f"\nStarting FULL SCALE GNN training on {device} for {epochs} epochs...")

    loss_history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        for data in train_loader:
            data = data.to(device)
            optimizer.zero_grad()
            out = model(data.x, data.edge_index, data.batch)
            loss = criterion(out, data.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * data.num_graphs

        avg_loss = total_loss / len(train_dataset)
        loss_history.append(avg_loss)

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d}/{epochs:03d}, Loss (MSE): {avg_loss:.4f}")

    # --- 3. رسم نمودار Loss Curve آموزش GNN ---
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, epochs + 1), loss_history, color="darkorange", lw=2)
    plt.title("GNN Training Loss Convergence", fontsize=14, fontweight="bold")
    plt.xlabel("Epochs", fontsize=12)
    plt.ylabel("Mean Squared Error (MSE)", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("Fig5_GNN_Loss_Curve.png", dpi=300)
    plt.show()

    # ارزیابی نهایی روی Test Set
    model.eval()
    preds_lambda, targets_lambda = [], []
    preds_chrom, targets_chrom = [], []

    with torch.no_grad():
        for data in test_loader:
            data = data.to(device)
            out = model(data.x, data.edge_index, data.batch)
            preds_lambda.extend(out[:, 0].cpu().numpy())
            targets_lambda.extend(data.y[:, 0].cpu().numpy())
            preds_chrom.extend(out[:, 1].cpu().numpy())
            targets_chrom.extend(data.y[:, 1].cpu().numpy())

    print("\n--- FULL SCALE GNN TEST RESULTS ---")
    corr_l, _ = pearsonr(targets_lambda, preds_lambda)
    print(
        f"Lambda_1 - Correlation: {corr_l:.4f} | RMSE: {np.sqrt(mean_squared_error(targets_lambda, preds_lambda)):.4f}"
    )

    corr_c, _ = pearsonr(targets_chrom, preds_chrom)
    print(
        f"Chromatic - Correlation: {corr_c:.4f} | RMSE: {np.sqrt(mean_squared_error(targets_chrom, preds_chrom)):.4f}"
    )


if __name__ == "__main__":
    train_full_scale_gnn(num_samples=50000, epochs=150)
