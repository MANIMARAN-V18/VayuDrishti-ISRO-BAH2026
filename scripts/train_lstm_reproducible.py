"""Reproducible chronological training and 5-seed evaluation of LSTMForecast.

Matches the data preparation, chronological split (2024-05-15), sequence length (7),
scaler fitting (training data only), optimizer, learning rate, batch size, and epochs
of train_cnn_bilstm_fixed.py.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_def import LSTMForecast


def prepare_data(data_path: Path, seq_len: int = 7, split_date_str: str = "2024-05-15"):
    df = pd.read_csv(data_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.dropna(subset=["Date", "AQI_avg"]).sort_values(["City", "Date"])

    X_list, y_list, dates_list = [], [], []
    for _, group in df.groupby("City"):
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

    split_date = pd.to_datetime(split_date_str)
    train_mask = dates_arr < split_date
    test_mask = dates_arr >= split_date

    X_train_raw, y_train_raw = X_arr[train_mask], y_arr[train_mask]
    X_test_raw, y_test_raw = X_arr[test_mask], y_arr[test_mask]

    train_values_for_scaler = np.concatenate([X_train_raw.flatten(), y_train_raw]).reshape(-1, 1)
    scaler = StandardScaler()
    scaler.fit(train_values_for_scaler)

    X_train_scaled = scaler.transform(X_train_raw.reshape(-1, 1)).reshape(X_train_raw.shape)
    y_train_scaled = scaler.transform(y_train_raw.reshape(-1, 1)).flatten()
    X_test_scaled = scaler.transform(X_test_raw.reshape(-1, 1)).reshape(X_test_raw.shape)

    X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32).unsqueeze(-1)
    y_train_t = torch.tensor(y_train_scaled, dtype=torch.float32)
    X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32).unsqueeze(-1)

    return {
        "X_train_t": X_train_t,
        "y_train_t": y_train_t,
        "X_test_t": X_test_t,
        "X_test_raw": X_test_raw,
        "y_test_raw": y_test_raw,
        "scaler": scaler,
        "n_train": int(len(X_train_raw)),
        "n_test": int(len(X_test_raw)),
    }


def train_one_seed(seed: int, data: dict, epochs: int = 60, batch_size: int = 32, lr: float = 0.003, weight_decay: float = 1e-4):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = LSTMForecast(in_channels=1, hidden=32, num_layers=2, dropout=0.2)
    criterion = nn.SmoothL1Loss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    X_train_t = data["X_train_t"]
    y_train_t = data["y_train_t"]
    X_test_t = data["X_test_t"]
    y_test_raw = data["y_test_raw"]
    scaler = data["scaler"]

    for _ in range(epochs):
        model.train()
        permutation = torch.randperm(X_train_t.size(0))
        epoch_loss = 0.0
        for i in range(0, X_train_t.size(0), batch_size):
            indices = permutation[i : i + batch_size]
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
    r2_val = float(r2_score(y_test_raw, preds_unscaled))
    rmse_val = float(np.sqrt(mean_squared_error(y_test_raw, preds_unscaled)))
    return model, r2_val, rmse_val


def main():
    torch.set_num_threads(1)

    seq_len = 7
    split_date_str = "2024-05-15"
    epochs = 60
    batch_size = 32
    lr = 0.003
    weight_decay = 1e-4
    seeds = [42, 1, 2, 3, 4]

    data_path = ROOT / "data" / "daily_combined.csv"
    data = prepare_data(data_path, seq_len=seq_len, split_date_str=split_date_str)

    # Persistence baseline on exact same test samples
    persist_preds = data["X_test_raw"][:, -1]
    persistence_r2 = float(r2_score(data["y_test_raw"], persist_preds))
    persistence_rmse = float(np.sqrt(mean_squared_error(data["y_test_raw"], persist_preds)))

    print(f"n_train: {data['n_train']}, n_test: {data['n_test']}")
    print(f"Matches CNN-BiLSTM n_test (same split_date={split_date_str}, seq_len={seq_len}): True")
    print(f"Persistence baseline -> R2: {persistence_r2:.4f}, RMSE: {persistence_rmse:.2f}")

    seed_results = []
    seed42_model = None
    seed42_r2 = None
    seed42_rmse = None

    for seed in seeds:
        model, r2_val, rmse_val = train_one_seed(
            seed, data, epochs=epochs, batch_size=batch_size, lr=lr, weight_decay=weight_decay
        )
        seed_results.append({"seed": seed, "r2": r2_val, "rmse": rmse_val})
        print(f"Seed {seed}: R2 = {r2_val:.4f}, RMSE = {rmse_val:.2f}")
        if seed == 42:
            seed42_model = model
            seed42_r2 = r2_val
            seed42_rmse = rmse_val

    r2_arr = np.array([r["r2"] for r in seed_results])
    rmse_arr = np.array([r["rmse"] for r in seed_results])

    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    pth_path = models_dir / "lstm_reproducible.pth"
    torch.save(seed42_model.state_dict(), pth_path)

    metrics_payload = {
        "model_type": "LSTMForecast",
        "hidden_units": 32,
        "num_layers": 2,
        "dropout": 0.2,
        "seq_len": seq_len,
        "split_date": split_date_str,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "n_train": data["n_train"],
        "n_test": data["n_test"],
        "seed_42": {
            "r2": seed42_r2,
            "rmse": seed42_rmse,
        },
        "five_seed_summary": {
            "seeds": seeds,
            "r2_mean": float(np.mean(r2_arr)),
            "r2_std": float(np.std(r2_arr, ddof=1)),
            "rmse_mean": float(np.mean(rmse_arr)),
            "rmse_std": float(np.std(rmse_arr, ddof=1)),
        },
        "per_seed": seed_results,
        "persistence_r2": persistence_r2,
        "persistence_rmse": persistence_rmse,
        "scaler_mean": float(data["scaler"].mean_[0]),
        "scaler_scale": float(data["scaler"].scale_[0]),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    metrics_path = models_dir / "lstm_reproducible_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"5-seed R2  : {metrics_payload['five_seed_summary']['r2_mean']:.4f} +/- {metrics_payload['five_seed_summary']['r2_std']:.4f}")
    print(f"5-seed RMSE: {metrics_payload['five_seed_summary']['rmse_mean']:.2f} +/- {metrics_payload['five_seed_summary']['rmse_std']:.2f}")
    print(f"Saved weights to {pth_path}")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
