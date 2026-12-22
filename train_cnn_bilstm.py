import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
import os

# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# 1. Attention Mechanism Layer
class TemporalAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, rnn_out):
        # rnn_out shape: (batch_size, seq_len, hidden_dim)
        scores = self.attn(rnn_out)  # (batch_size, seq_len, 1)
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(weights * rnn_out, dim=1)  # (batch_size, hidden_dim)
        return context, weights

# 2. CNN + Bidirectional LSTM + Attention Architecture
class CNN_BiLSTM_Attention(nn.Module):
    def __init__(self, in_channels=1, cnn_filters=32, lstm_hidden=64):
        super().__init__()
        # 1D Convolution for spatial/local temporal feature extraction
        self.conv1 = nn.Conv1d(in_channels=in_channels, out_channels=cnn_filters, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(in_channels=cnn_filters, out_channels=cnn_filters, kernel_size=3, padding=1)
        
        # Bi-LSTM Layer (2 * lstm_hidden output)
        self.bilstm = nn.LSTM(
            input_size=cnn_filters,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2
        )
        
        # Self-Attention Mechanism across timesteps
        self.attention = TemporalAttention(hidden_dim=lstm_hidden * 2)
        
        # Dense Decision Layers with Residual / Dropout
        self.fc1 = nn.Linear(lstm_hidden * 2, 32)
        self.drop = nn.Dropout(0.2)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):
        # x shape: (batch_size, seq_len, 1) -> transpose for conv1d: (batch_size, 1, seq_len)
        x_conv = x.transpose(1, 2)
        out_c = self.relu(self.conv1(x_conv))
        out_c = self.relu(self.conv2(out_c))
        
        # transpose back for LSTM: (batch_size, seq_len, cnn_filters)
        out_lstm_in = out_c.transpose(1, 2)
        out_bilstm, _ = self.bilstm(out_lstm_in)
        
        # Attention pooling
        context, _ = self.attention(out_bilstm)
        
        # Fully Connected Head
        out = self.relu(self.fc1(context))
        out = self.drop(out)
        out = self.fc2(out)
        return out.squeeze(-1)

# 3. Data Preparation & Chronological Train/Test Split
print("Loading CPCB Ground Truth Dataset (15 Cities)...")
df = pd.read_csv("data/daily_combined.csv")
df["Date"] = pd.to_datetime(df["Date"])
df = df.dropna(subset=["Date", "AQI_avg"]).sort_values(["City", "Date"])

seq_len = 7
X_list, y_list, dates_list = [], [], []

for city, group in df.groupby("City"):
    aqi_vals = group["AQI_avg"].values
    d_vals = group["Date"].values
    if len(aqi_vals) > seq_len:
        for i in range(len(aqi_vals) - seq_len):
            X_list.append(aqi_vals[i:i+seq_len])
            y_list.append(aqi_vals[i+seq_len])
            dates_list.append(d_vals[i+seq_len])

X_arr = np.array(X_list)
y_arr = np.array(y_list)
dates_arr = np.array(dates_list)

# Chronological Time-based split: Train on earlier dates, test on latest unseen dates
split_date = pd.to_datetime("2024-05-15")
train_mask = dates_arr < split_date
test_mask = dates_arr >= split_date

X_train_raw, y_train_raw = X_arr[train_mask], y_arr[train_mask]
X_test_raw, y_test_raw = X_arr[test_mask], y_arr[test_mask]

# Global consistent scaling fitted on training set
scaler = StandardScaler()
X_train_flat = X_train_raw.flatten().reshape(-1, 1)
scaler.fit(X_train_flat)

X_train_scaled = scaler.transform(X_train_raw.reshape(-1, 1)).reshape(X_train_raw.shape)
y_train_scaled = scaler.transform(y_train_raw.reshape(-1, 1)).flatten()

X_test_scaled = scaler.transform(X_test_raw.reshape(-1, 1)).reshape(X_test_raw.shape)
y_test_scaled = scaler.transform(y_test_raw.reshape(-1, 1)).flatten()

# Convert to Tensors
X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32).unsqueeze(-1)
y_train_t = torch.tensor(y_train_scaled, dtype=torch.float32)

X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32).unsqueeze(-1)

# 4. Training Model
model = CNN_BiLSTM_Attention()
criterion = nn.SmoothL1Loss()
optimizer = optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

print(f"Training CNN-BiLSTM-Attention across {len(X_train_t)} sequences...")
epochs = 60
batch_size = 32

for epoch in range(epochs):
    model.train()
    permutation = torch.randperm(X_train_t.size(0))
    epoch_loss = 0
    for i in range(0, X_train_t.size(0), batch_size):
        indices = permutation[i:i+batch_size]
        batch_x, batch_y = X_train_t[indices], y_train_t[indices]
        
        optimizer.zero_grad()
        preds = model(batch_x)
        loss = criterion(preds, batch_y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    
    scheduler.step(epoch_loss)

# 5. Validation & Evaluation on Test Set
model.eval()
with torch.no_grad():
    preds_scaled = model(X_test_t).numpy()

preds_unscaled = scaler.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
r2 = r2_score(y_test_raw, preds_unscaled)
rmse = np.sqrt(mean_squared_error(y_test_raw, preds_unscaled))

print("\n==========================================")
print("CNN-BiLSTM + Attention Results (Time Split):")
print(f"Test R2 Score: {r2:.4f}")
print(f"Test RMSE:     {rmse:.2f}")
print("==========================================")

# 6. Save model artifacts
os.makedirs("models", exist_ok=True)
torch.save({
    "model_state_dict": model.state_dict(),
    "scaler_mean": scaler.mean_[0],
    "scaler_scale": scaler.scale_[0],
    "r2": r2,
    "rmse": rmse
}, "models/cnn_bilstm_attention_15city.pth")
print("Saved models/cnn_bilstm_attention_15city.pth successfully!")
