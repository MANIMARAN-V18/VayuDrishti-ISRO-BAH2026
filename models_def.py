import torch
import torch.nn as nn

class LSTMForecast(nn.Module):
    """
    Autoregressive 2-layer LSTM model for multi-day AQI sequence forecasting.
    """
    def __init__(self, in_channels=1, hidden=32, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=in_channels,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc1 = nn.Linear(hidden, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 1)

    def forward(self, x):
        # x shape: (batch_size, seq_len, in_channels)
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.relu(self.fc1(out))
        return self.fc2(out).squeeze(-1)

class TemporalAttention(nn.Module):
    """
    Self-attention layer over temporal sequence dimensions.
    """
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1)

    def forward(self, rnn_out):
        # rnn_out: (batch_size, seq_len, hidden_dim)
        scores = self.attn(rnn_out)
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(weights * rnn_out, dim=1)
        return context, weights

class CNN_BiLSTM_Attention(nn.Module):
    """
    Hybrid 1D-CNN + Bidirectional LSTM + Temporal Attention deep network.
    """
    def __init__(self, in_channels=1, cnn_filters=32, lstm_hidden=64, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=in_channels, out_channels=cnn_filters, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(in_channels=cnn_filters, out_channels=cnn_filters, kernel_size=3, padding=1)
        self.bilstm = nn.LSTM(
            input_size=cnn_filters,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )
        self.attention = TemporalAttention(hidden_dim=lstm_hidden * 2)
        self.fc1 = nn.Linear(lstm_hidden * 2, 32)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):
        # x: (batch_size, seq_len, 1) -> transpose to (batch_size, 1, seq_len)
        x_conv = x.transpose(1, 2)
        out_c = self.relu(self.conv1(x_conv))
        out_c = self.relu(self.conv2(out_c))
        # Back to (batch_size, seq_len, cnn_filters)
        out_lstm_in = out_c.transpose(1, 2)
        out_bilstm, _ = self.bilstm(out_lstm_in)
        context, _ = self.attention(out_bilstm)
        out = self.relu(self.fc1(context))
        out = self.drop(out)
        out = self.fc2(out)
        return out.squeeze(-1)

