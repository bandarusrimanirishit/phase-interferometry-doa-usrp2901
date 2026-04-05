import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, random_split

# =============================
# LOAD DATA
# =============================
X = np.load("X_data.npy")
y = np.load("y_data.npy")

# convert angle to radians
y_rad = np.deg2rad(y)

# target = cos/sin (IMPORTANT)
y_target = np.stack([np.cos(y_rad), np.sin(y_rad)], axis=1)

# convert to torch
X = torch.tensor(X, dtype=torch.float32)
y_target = torch.tensor(y_target, dtype=torch.float32)

# =============================
# DATASET + 80:20 SPLIT
# =============================
dataset = TensorDataset(X, y_target)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)

print(f"Train: {train_size}, Validation: {val_size}")

# =============================
# MODEL (LIGHTWEIGHT)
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

# =============================
# LOSS + OPTIMIZER
# =============================
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

# =============================
# TRAINING LOOP (50 EPOCHS)
# =============================
EPOCHS = 150

for epoch in range(EPOCHS):

    # ---- TRAIN ----
    model.train()
    train_loss = 0

    for xb, yb in train_loader:
        pred = model(xb)
        loss = loss_fn(pred, yb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    # ---- VALIDATION ----
    model.eval()
    val_loss = 0

    with torch.no_grad():
        for xb, yb in val_loader:
            pred = model(xb)
            loss = loss_fn(pred, yb)
            val_loss += loss.item()

    print(f"Epoch {epoch+1:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

# =============================
# SAVE MODEL
# =============================
torch.save(model.state_dict(), "model.pth")

print("\nTraining complete. Model saved as model.pth")