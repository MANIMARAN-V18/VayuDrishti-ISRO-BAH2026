import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

from models_def import CNN_BiLSTM_Attention

def train_cnn_bilstm():
    torch.manual_seed(42)
    np.random.seed(42)

    data_path = os.path.join("data", "daily_combined.csv")
    df = pd.read_csv(data_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.dropna(subset=["Date", "AQI_avg"]).sort_values(["City", "Date"])

    seq_len = 7
    X_list, y_list, dates_list = [], [], []

    for city, group in df.groupby("City"):
        aqi_vals = group["AQI_avg"].values
        d_vals = group["Date"].values
        if len(aqi_vals) > seq_len:
            for i in range(len(aqi_vals) - seq_len):
                X_list.append(aqi_vals[i : i + seq_len])
                y_list.append(aqi_vals[i + seq_len])
                dates_list.append(d_vals[i + seq_len])

    X_arr = np.array(X_list)
    y_arr = np.array(y_list)
    dates_arr = np.array(dates_list)

    # Chronological time-based split (same chronological boundary as standard)
    split_date = pd.to_datetime("2024-05-15")
    train_mask = dates_arr < split_date
    test_mask = dates_arr >= split_date

    X_train_raw, y_train_raw = X_arr[train_mask], y_arr[train_mask]
    X_test_raw, y_test_raw = X_arr[test_mask], y_arr[test_mask]

    # Persistence Baseline: tomorrow = today (last day of 7-day window)
    persistence_preds = X_test_raw[:, -1]
    r2_persist = r2_score(y_test_raw, persistence_preds)
    rmse_persist = np.sqrt(mean_squared_error(y_test_raw, persistence_preds))

    # Fit StandardScaler on training windows and targets only
    train_values_for_scaler = np.concatenate([X_train_raw.flatten(), y_train_raw]).reshape(-1, 1)
    scaler = StandardScaler()
    scaler.fit(train_values_for_scaler)

    X_train_scaled = scaler.transform(X_train_raw.reshape(-1, 1)).reshape(X_train_raw.shape)
    y_train_scaled = scaler.transform(y_train_raw.reshape(-1, 1)).flatten()

    X_test_scaled = scaler.transform(X_test_raw.reshape(-1, 1)).reshape(X_test_raw.shape)
    y_test_scaled = scaler.transform(y_test_raw.reshape(-1, 1)).flatten()

    X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32).unsqueeze(-1)
    y_train_t = torch.tensor(y_train_scaled, dtype=torch.float32)
    X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32).unsqueeze(-1)

    hyperparameters = {
        "in_channels": 1,
        "cnn_filters": 32,
        "lstm_hidden": 64,
        "dropout": 0.2,
        "lr": 0.003,
        "weight_decay": 1e-4,
        "batch_size": 32,
        "epochs": 60,
        "seq_len": seq_len,
        "split_date": "2024-05-15"
    }

    model = CNN_BiLSTM_Attention(
        in_channels=hyperparameters["in_channels"],
        cnn_filters=hyperparameters["cnn_filters"],
        lstm_hidden=hyperparameters["lstm_hidden"],
        dropout=hyperparameters["dropout"]
    )
    criterion = nn.SmoothL1Loss()
    optimizer = optim.AdamW(model.parameters(), lr=hyperparameters["lr"], weight_decay=hyperparameters["weight_decay"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    for epoch in range(hyperparameters["epochs"]):
        model.train()
        permutation = torch.randperm(X_train_t.size(0))
        epoch_loss = 0
        for i in range(0, X_train_t.size(0), hyperparameters["batch_size"]):
            indices = permutation[i : i + hyperparameters["batch_size"]]
            bx, by = X_train_t[indices], y_train_t[indices]
            optimizer.zero_grad()
            preds = model(bx)
            loss = criterion(preds, by)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step(epoch_loss)

    model.eval()
    with torch.no_grad():
        preds_scaled = model(X_test_t).numpy()

    preds_unscaled = scaler.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
    r2_cnn = r2_score(y_test_raw, preds_unscaled)
    rmse_cnn = np.sqrt(mean_squared_error(y_test_raw, preds_unscaled))

    print("==========================================")
    print("PERSISTENCE BASELINE (Tomorrow = Today):")
    print(f"Persistence R2 Score: {r2_persist:.4f}")
    print(f"Persistence RMSE:     {rmse_persist:.2f}")
    print("------------------------------------------")
    print("CNN-BiLSTM-ATTENTION (Chronological Test):")
    print(f"CNN-BiLSTM Test R2:   {r2_cnn:.4f}")
    print(f"CNN-BiLSTM Test RMSE: {rmse_cnn:.2f}")
    print(f"Scaler Mean:          {scaler.mean_[0]:.4f}")
    print(f"Scaler Scale:         {scaler.scale_[0]:.4f}")
    print("==========================================")

    # Save checkpoint with state_dict, scalers and hyperparameters
    os.makedirs("models", exist_ok=True)
    checkpoint_path = "models/cnn_bilstm_attention_15city.pth"
    torch.save({
        "model_state_dict": model.state_dict(),
        "scaler_mean": float(scaler.mean_[0]),
        "scaler_scale": float(scaler.scale_[0]),
        "r2": float(r2_cnn),
        "rmse": float(rmse_cnn),
        "persistence_r2": float(r2_persist),
        "persistence_rmse": float(rmse_persist),
        "hyperparameters": hyperparameters
    }, checkpoint_path)
    print(f"Saved complete checkpoint with state_dict, scalers and hyperparameters to {checkpoint_path}.")

    return r2_cnn, rmse_cnn, r2_persist, rmse_persist

if __name__ == "__main__":
    train_cnn_bilstm()

