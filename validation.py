import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, random_split

# =============================
# LOAD DATA
# =============================
X = np.load("X_data.npy")
y = np.load("y_data.npy")

y_rad = np.deg2rad(y)
y_target = np.stack([np.cos(y_rad), np.sin(y_rad)], axis=1)

X = torch.tensor(X, dtype=torch.float32)
y_target = torch.tensor(y_target, dtype=torch.float32)
y_true_deg = torch.tensor(y, dtype=torch.float32)

# =============================
# SAME 80:20 SPLIT (IMPORTANT)
# =============================
dataset = TensorDataset(X, y_target, y_true_deg)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)

# =============================
# MODEL (same as training)
# =============================
class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, 2)
        )

    def forward(self, x):
        return self.net(x)

model = SimpleModel()
model.load_state_dict(torch.load("model.pth"))
model.eval()

# =============================
# VALIDATION
# =============================
total_error = 0
count = 0

print("\nSample Predictions:\n")

with torch.no_grad():
    for i, (xb, yb, y_deg) in enumerate(val_loader):
        pred = model(xb)

        cos_theta = pred[:, 0]
        sin_theta = pred[:, 1]

        # convert to angle
        pred_angle = torch.atan2(sin_theta, cos_theta)
        pred_angle_deg = torch.rad2deg(pred_angle)

        # angular error (important wrap-safe)
        error = torch.abs(pred_angle_deg - y_deg)
        error = torch.minimum(error, 360 - error)

        total_error += error.sum().item()
        count += len(error)

        # print few samples
        if i == 0:
            for j in range(10):
                print(f"True: {y_deg[j].item():6.2f} | Pred: {pred_angle_deg[j].item():6.2f} | Error: {error[j].item():5.2f}")

# =============================
# FINAL METRIC
# =============================
mae = total_error / count

print("\n==============================")
print(f"Validation MAE: {mae:.2f} degrees")
print("==============================")