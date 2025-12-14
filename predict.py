"""
Prediction script for time series forecasting models.
"""

import torch
import numpy as np
import pickle
import matplotlib.pyplot as plt
from pathlib import Path

from config import Config
from forecast.models import TimeSeriesForecaster, TransformerForecaster


def load_model(config, device='cpu'):
    """
    Load trained model from checkpoint.
    
    Args:
        config: Configuration object
        device: Device to load model on
        
    Returns:
        tuple: (model, checkpoint_dict)
    """
    checkpoint_path = config.MODEL_SAVE_PATH / 'best_model.pth'
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Create model
    if config.MODEL_TYPE == 'LSTM':
        model = TimeSeriesForecaster(
            input_size=config.LSTM_INPUT_SIZE,
            hidden_size=config.LSTM_HIDDEN_SIZE,
            num_layers=config.LSTM_NUM_LAYERS,
            forecast_horizon=config.FORECAST_HORIZON,
            dropout=config.LSTM_DROPOUT,
            bidirectional=config.LSTM_BIDIRECTIONAL
        )
    elif config.MODEL_TYPE == 'Transformer':
        model = TransformerForecaster(
            d_model=config.TRANSFORMER_D_MODEL,
            nhead=config.TRANSFORMER_NHEAD,
            num_layers=config.TRANSFORMER_NUM_LAYERS,
            forecast_horizon=config.FORECAST_HORIZON,
            dropout=config.TRANSFORMER_DROPOUT,
            max_seq_len=config.TRANSFORMER_MAX_SEQ_LEN
        )
    else:
        raise ValueError(f"Unknown model type: {config.MODEL_TYPE}")
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    model = model.to(device)
    
    return model, checkpoint


def load_scaler(config):
    """
    Load fitted scaler.
    
    Args:
        config: Configuration object
        
    Returns:
        Scaler object or None
    """
    scaler_path = config.MODEL_SAVE_PATH / 'scaler.pkl'
    if scaler_path.exists():
        with open(scaler_path, 'rb') as f:
            return pickle.load(f)
    return None


def predict(model, data, sequence_length, forecast_horizon, scaler=None, device='cpu'):
    """
    Make predictions on new data.
    
    Args:
        model: Trained model
        data: numpy array of shape (num_items, num_time_intervals)
        sequence_length: length of input sequence
        forecast_horizon: number of steps to forecast
        scaler: fitted scaler for denormalization
        device: device to run on
        
    Returns:
        numpy array of predictions with shape (num_items, forecast_horizon)
    """
    model.eval()
    num_items, num_time = data.shape
    
    # Normalize if scaler provided
    if scaler is not None:
        data_normalized = scaler.transform(data.T).T
    else:
        data_normalized = data
    
    predictions = []
    
    with torch.no_grad():
        for item_idx in range(num_items):
            # Get last sequence_length points
            sequence = data_normalized[item_idx, -sequence_length:]
            sequence_tensor = torch.FloatTensor(sequence).unsqueeze(0).unsqueeze(0).to(device)
            
            # Predict
            forecast = model(sequence_tensor)
            forecast = forecast.cpu().numpy()[0, 0, :]
            
            # Denormalize if scaler provided
            if scaler is not None:
                # Create dummy array for inverse transform
                dummy = np.zeros((forecast_horizon, num_items))
                dummy[:, item_idx] = forecast
                forecast_denorm = scaler.inverse_transform(dummy)[:, item_idx]
                forecast = forecast_denorm
            
            predictions.append(forecast)
    
    return np.array(predictions)


def plot_predictions(data, predictions, num_items_to_plot=5, save_path=None):
    """
    Plot actual vs predicted values for some items.
    
    Args:
        data: Historical data, shape (num_items, num_time_intervals)
        predictions: Forecasted values, shape (num_items, forecast_horizon)
        num_items_to_plot: Number of items to plot
        save_path: Path to save the plot
    """
    num_items, num_time = data.shape
    forecast_horizon = predictions.shape[1]
    
    num_items_to_plot = min(num_items_to_plot, num_items)
    
    fig, axes = plt.subplots(num_items_to_plot, 1, figsize=(12, 3*num_items_to_plot))
    if num_items_to_plot == 1:
        axes = [axes]
    
    for i in range(num_items_to_plot):
        ax = axes[i]
        ax.plot(range(num_time), data[i], label='Historical', 
               color='blue', linewidth=2, alpha=0.8)
        ax.plot(range(num_time, num_time + forecast_horizon), 
               predictions[i], label='Forecast', 
               color='red', linestyle='--', marker='o', 
               linewidth=2, markersize=6, alpha=0.8)
        ax.axvline(x=num_time-1, color='gray', linestyle=':', 
                  alpha=0.5, linewidth=1, label='Forecast Start')
        ax.set_title(f'Item {i+1} Forecast', fontsize=12, fontweight='bold')
        ax.set_xlabel('Time', fontsize=10)
        ax.set_ylabel('Value', fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    plt.close()


if __name__ == '__main__':
    config = Config()
    config.create_directories()
    device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')
    
    # Load model and scaler
    print("Loading model...")
    model, checkpoint = load_model(config, device)
    scaler = load_scaler(config)
    
    print(f"Model loaded from epoch {checkpoint.get('epoch', 'unknown')}")
    print(f"Validation loss: {checkpoint.get('val_loss', 'unknown'):.6f}")
    
    # Generate or load your test data here
    # For demonstration, using synthetic data
    print("\nGenerating test data...")
    np.random.seed(42)
    test_data = np.random.randn(10, 50)
    # Add some pattern
    for i in range(10):
        trend = np.linspace(0, 1, 50)
        seasonality = 0.3 * np.sin(2 * np.pi * np.arange(50) / 12)
        test_data[i] += trend + seasonality
    
    # Make predictions
    print("Making predictions...")
    predictions = predict(
        model, test_data, 
        config.SEQUENCE_LENGTH, 
        config.FORECAST_HORIZON,
        scaler=scaler,
        device=device
    )
    
    # Plot results
    plot_path = config.RESULTS_SAVE_PATH / 'predictions.png'
    plot_predictions(
        test_data, predictions, 
        num_items_to_plot=5,
        save_path=plot_path
    )
    
    print(f'\nPredictions complete!')
    print(f'Prediction shape: {predictions.shape}')
    print(f'Forecast horizon: {config.FORECAST_HORIZON} time steps')
    print(f'Results saved to: {plot_path}')

