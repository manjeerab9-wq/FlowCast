
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import joblib
import os

print("=" * 70)
print("FLOWCAST LSTM TRAFFIC VOLUME TRAINING")
print("=" * 70)

# Reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nTraining device:", device)

# Load sequences
X_train = np.load(
    "data/processed/X_train_lstm.npy"
)

y_train = np.load(
    "data/processed/y_train_lstm.npy"
)

X_test = np.load(
    "data/processed/X_test_lstm.npy"
)

y_test = np.load(
    "data/processed/y_test_lstm.npy"
)

print("\nDATA LOADED")
print("Training:", X_train.shape)
print("Testing:", X_test.shape)

# Convert targets to float32
y_train = y_train.astype(np.float32)
y_test = y_test.astype(np.float32)

# Normalize target using training statistics only
target_mean = y_train.mean()
target_std = y_train.std()

y_train_scaled = (y_train - target_mean) / target_std
y_test_scaled = (y_test - target_mean) / target_std

# Convert to tensors
X_train_tensor = torch.tensor(
    X_train,
    dtype=torch.float32
)

y_train_tensor = torch.tensor(
    y_train_scaled,
    dtype=torch.float32
).unsqueeze(1)

X_test_tensor = torch.tensor(
    X_test,
    dtype=torch.float32
)

# DataLoader
train_dataset = TensorDataset(
    X_train_tensor,
    y_train_tensor
)

train_loader = DataLoader(
    train_dataset,
    batch_size=256,
    shuffle=True
)

# LSTM architecture
class TrafficLSTM(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size=64,
        num_layers=2,
        dropout=0.2
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1)
        )

    def forward(self, x):

        output, _ = self.lstm(x)

        last_output = output[:, -1, :]

        return self.fc(last_output)


# Initialize model
model = TrafficLSTM(
    input_size=X_train.shape[2]
).to(device)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

print("\nMODEL INFORMATION")
print(model)

# Training
EPOCHS = 20

best_loss = float("inf")
patience = 4
counter = 0

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    for batch_X, batch_y in train_loader:

        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()

        predictions = model(batch_X)

        loss = criterion(
            predictions,
            batch_y
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * len(batch_X)

    epoch_loss = total_loss / len(train_dataset)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Training Loss: {epoch_loss:.6f}"
    )

    # Save best model based on training loss
    if epoch_loss < best_loss:

        best_loss = epoch_loss
        counter = 0

        os.makedirs("models", exist_ok=True)

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "input_size": X_train.shape[2],
                "target_mean": float(target_mean),
                "target_std": float(target_std)
            },
            "models/lstm_traffic_volume.pth"
        )

    else:

        counter += 1

    if counter >= patience:
        print("Early stopping triggered.")
        break

# Load best saved model
checkpoint = torch.load(
    "models/lstm_traffic_volume.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

# Evaluation
model.eval()

predictions_scaled = []

with torch.no_grad():

    for start in range(0, len(X_test_tensor), 512):

        batch = X_test_tensor[
            start:start + 512
        ].to(device)

        batch_predictions = model(batch)

        predictions_scaled.extend(
            batch_predictions.cpu().numpy().ravel()
        )

predictions = (
    np.array(predictions_scaled) * target_std
    + target_mean
)

# Metrics
mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

mape = np.mean(
    np.abs(
        (y_test - predictions)
        / np.maximum(np.abs(y_test), 1e-8)
    )
) * 100

r2 = r2_score(
    y_test,
    predictions
)

print("\n" + "=" * 70)
print("LSTM TRAFFIC VOLUME RESULTS")
print("=" * 70)

print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAPE: {mape:.2f}%")
print(f"R2:   {r2:.4f}")

print("\nModel saved: models/lstm_traffic_volume.pth")
