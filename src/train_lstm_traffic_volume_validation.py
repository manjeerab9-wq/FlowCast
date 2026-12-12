
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BATCH_SIZE = 256
EPOCHS = 50
LEARNING_RATE = 0.001
PATIENCE = 7

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 65)
print("LSTM TRAFFIC VOLUME - VALIDATION TRAINING")
print("=" * 65)
print("Device:", DEVICE)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

X_train = np.load("data/processed/X_train_lstm_validation.npy")
y_train = np.load("data/processed/y_train_lstm_validation.npy")

X_val = np.load("data/processed/X_val_lstm.npy")
y_val = np.load("data/processed/y_val_lstm.npy")

print("\nDATA SHAPES")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)
print("X_val:", X_val.shape)
print("y_val:", y_val.shape)

# --------------------------------------------------
# NORMALIZE TARGET USING TRAINING DATA ONLY
# --------------------------------------------------

target_mean = float(np.mean(y_train))
target_std = float(np.std(y_train))

if target_std == 0:
    raise ValueError("Training target standard deviation is zero.")

y_train_scaled = (y_train - target_mean) / target_std
y_val_scaled = (y_val - target_mean) / target_std

# --------------------------------------------------
# PYTORCH DATASETS
# --------------------------------------------------

X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(
    y_train_scaled, dtype=torch.float32
).reshape(-1, 1)

X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
y_val_tensor = torch.tensor(
    y_val_scaled, dtype=torch.float32
).reshape(-1, 1)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# --------------------------------------------------
# LSTM MODEL
# --------------------------------------------------

class TrafficLSTM(nn.Module):

    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        output, _ = self.lstm(x)
        last_output = output[:, -1, :]
        return self.fc(last_output)


model = TrafficLSTM(
    input_size=X_train.shape[2]
).to(DEVICE)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# --------------------------------------------------
# TRAINING WITH EARLY STOPPING
# --------------------------------------------------

best_val_loss = float("inf")
best_epoch = 0
epochs_without_improvement = 0
best_state = None

print("\nSTARTING TRAINING")
print("-" * 65)

for epoch in range(1, EPOCHS + 1):

    # Training
    model.train()
    train_loss_total = 0.0

    for batch_X, batch_y in train_loader:

        batch_X = batch_X.to(DEVICE)
        batch_y = batch_y.to(DEVICE)

        optimizer.zero_grad()

        predictions = model(batch_X)
        loss = criterion(predictions, batch_y)

        loss.backward()
        optimizer.step()

        train_loss_total += loss.item() * len(batch_X)

    train_loss = train_loss_total / len(train_dataset)

    # Validation
    model.eval()
    val_loss_total = 0.0

    with torch.no_grad():

        for batch_X, batch_y in val_loader:

            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            predictions = model(batch_X)
            loss = criterion(predictions, batch_y)

            val_loss_total += loss.item() * len(batch_X)

    val_loss = val_loss_total / len(val_dataset)

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.5f} | "
        f"Validation Loss: {val_loss:.5f}"
    )

    # Save best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0

    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:

        print("\nEARLY STOPPING TRIGGERED")
        break

# --------------------------------------------------
# RESTORE BEST MODEL
# --------------------------------------------------

if best_state is None:
    raise RuntimeError("No valid model checkpoint was produced.")

model.load_state_dict(best_state)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "target_mean": target_mean,
        "target_std": target_std,
        "input_size": X_train.shape[2],
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss
    },
    "models/lstm_traffic_volume_validation.pth"
)

print("\nBEST MODEL SAVED")
print("Best epoch:", best_epoch)
print("Best validation loss:", round(best_val_loss, 6))

# --------------------------------------------------
# VALIDATION METRICS
# --------------------------------------------------

model.eval()
predictions_scaled = []

with torch.no_grad():

    for batch_X, _ in val_loader:

        batch_X = batch_X.to(DEVICE)
        outputs = model(batch_X)

        predictions_scaled.extend(
            outputs.cpu().numpy().flatten()
        )

predictions_scaled = np.array(predictions_scaled)

predictions = (
    predictions_scaled * target_std + target_mean
)

actual = y_val

mae = mean_absolute_error(actual, predictions)
rmse = np.sqrt(mean_squared_error(actual, predictions))
mape = mean_absolute_percentage_error(actual, predictions) * 100
r2 = r2_score(actual, predictions)

print("\n" + "=" * 65)
print("LSTM VALIDATION RESULTS")
print("=" * 65)

print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"MAPE: {mape:.2f}%")
print(f"R2:   {r2:.4f}")

print("\nValidation training completed successfully.")
