import torch
import torch.nn as nn
import torch.nn.functional as F


class TimeSeriesForecaster(nn.Module):
    """
    LSTM-based time series forecaster for multi-item time series.
    Input shape: (batch_size, num_items, sequence_length)
    Output shape: (batch_size, num_items, forecast_horizon)
    """
    
    def __init__(self, input_size=1, hidden_size=128, num_layers=2, 
                 forecast_horizon=1, dropout=0.2, bidirectional=False):
        super(TimeSeriesForecaster, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.forecast_horizon = forecast_horizon
        self.bidirectional = bidirectional
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # Calculate output size based on bidirectional
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        
        # Fully connected layers for forecasting
        self.fc1 = nn.Linear(lstm_output_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, forecast_horizon)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        """
        Args:
            x: (batch_size, num_items, sequence_length, input_size)
               or (batch_size, num_items, sequence_length) if input_size=1
        Returns:
            forecast: (batch_size, num_items, forecast_horizon)
        """
        batch_size, num_items, seq_len = x.shape[:3]
        
        # Reshape to process all items: (batch * items, seq_len, input_size)
        if len(x.shape) == 3:
            x = x.unsqueeze(-1)  # Add input_size dimension
        
        x = x.view(batch_size * num_items, seq_len, -1)
        
        # LSTM forward pass
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Use the last output from LSTM
        last_output = lstm_out[:, -1, :]  # (batch * items, hidden_size)
        
        # Forecast future values
        out = F.relu(self.fc1(last_output))
        out = self.dropout(out)
        forecast = self.fc2(out)  # (batch * items, forecast_horizon)
        
        # Reshape back to (batch_size, num_items, forecast_horizon)
        forecast = forecast.view(batch_size, num_items, self.forecast_horizon)
        
        return forecast


class TransformerForecaster(nn.Module):
    """
    Transformer-based time series forecaster (alternative architecture).
    """
    
    def __init__(self, d_model=128, nhead=8, num_layers=3, 
                 forecast_horizon=1, dropout=0.1, max_seq_len=100):
        super(TransformerForecaster, self).__init__()
        
        self.d_model = d_model
        self.forecast_horizon = forecast_horizon
        
        # Input projection
        self.input_projection = nn.Linear(1, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_seq_len)
        
        # Transformer encoder
        encoder_layers = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        
        # Output projection
        self.output_projection = nn.Linear(d_model, forecast_horizon)
        
    def forward(self, x):
        """
        Args:
            x: (batch_size, num_items, sequence_length)
        Returns:
            forecast: (batch_size, num_items, forecast_horizon)
        """
        batch_size, num_items, seq_len = x.shape
        
        # Reshape to process all items
        x = x.view(batch_size * num_items, seq_len, 1)
        
        # Project and add positional encoding
        x = self.input_projection(x) * (self.d_model ** 0.5)
        x = self.pos_encoder(x)
        
        # Transformer encoding
        encoded = self.transformer_encoder(x)
        
        # Use mean pooling or last timestep
        pooled = encoded.mean(dim=1)  # (batch * items, d_model)
        
        # Forecast
        forecast = self.output_projection(pooled)
        forecast = forecast.view(batch_size, num_items, self.forecast_horizon)
        
        return forecast


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer."""
    
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

