"""
Training script for time series forecasting models.
"""

import torch
import numpy as np
import pickle
from pathlib import Path

from config import Config
from forecast.models import TimeSeriesForecaster, TransformerForecaster
from forecast.data_utils import create_simple_dataloader
from forecast.trainer import train_model


def set_seed(seed):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def create_model(config):
    """
    Create model based on configuration.
    
    Args:
        config: Configuration object
        
    Returns:
        Model instance
    """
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
    
    return model


def generate_synthetic_data(num_items=10, num_time_intervals=100, seed=42):
    """
    Generate synthetic time series data for testing.
    
    Args:
        num_items: Number of items (rows)
        num_time_intervals: Number of time intervals (columns)
        seed: Random seed
        
    Returns:
        numpy array of shape (num_items, num_time_intervals)
    """
    np.random.seed(seed)
    data = np.random.randn(num_items, num_time_intervals)
    
    # Add trend and seasonality
    for i in range(num_items):
        trend = np.linspace(0, 2, num_time_intervals)
        seasonality = 0.5 * np.sin(2 * np.pi * np.arange(num_time_intervals) / 12)
        noise = np.random.randn(num_time_intervals) * 0.1
        data[i] += trend + seasonality + noise
    
    return data


def split_data(data, train_split, val_split, test_split):
    """
    Split data into train, validation, and test sets along time dimension.
    
    Args:
        data: numpy array of shape (num_items, num_time_intervals)
        train_split: Fraction of data for training
        val_split: Fraction of data for validation
        test_split: Fraction of data for testing
        
    Returns:
        tuple: (train_data, val_data, test_data)
    """
    assert abs(train_split + val_split + test_split - 1.0) < 1e-6, \
        "Splits must sum to 1.0"
    
    num_time = data.shape[1]
    train_end = int(train_split * num_time)
    val_end = int((train_split + val_split) * num_time)
    
    train_data = data[:, :train_end]
    val_data = data[:, train_end:val_end]
    test_data = data[:, val_end:]
    
    return train_data, val_data, test_data


def load_data_from_file(file_path):
    """
    Load data from file (CSV, NPY, etc.).
    
    Args:
        file_path: Path to data file
        
    Returns:
        numpy array of shape (num_items, num_time_intervals)
    """
    file_path = Path(file_path)
    
    if file_path.suffix == '.npy':
        return np.load(file_path)
    elif file_path.suffix == '.csv':
        import pandas as pd
        df = pd.read_csv(file_path, index_col=0)
        return df.values
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")


if __name__ == '__main__':
    # Load configuration
    config = Config()
    config.validate()
    config.create_directories()
    
    # Set random seed for reproducibility
    set_seed(config.RANDOM_SEED)
    
    # Load or generate data
    # Option 1: Generate synthetic data (for testing)
    print("Generating synthetic data...")
    data = generate_synthetic_data(num_items=10, num_time_intervals=200)
    
    # Option 2: Load from file (uncomment and modify as needed)
    # data = load_data_from_file(config.DATA_PATH / 'your_data.csv')
    
    # Split data
    train_data, val_data, test_data = split_data(
        data, config.TRAIN_SPLIT, config.VAL_SPLIT, config.TEST_SPLIT
    )
    
    print(f"\nData shapes:")
    print(f"  Full data: {data.shape}")
    print(f"  Train: {train_data.shape}")
    print(f"  Validation: {val_data.shape}")
    print(f"  Test: {test_data.shape}")
    
    # Create data loaders
    print("\nCreating data loaders...")
    train_loader, scaler = create_simple_dataloader(
        train_data, config.SEQUENCE_LENGTH, config.FORECAST_HORIZON,
        batch_size=config.BATCH_SIZE, normalize=config.NORMALIZE, shuffle=True
    )
    
    val_loader, _ = create_simple_dataloader(
        val_data, config.SEQUENCE_LENGTH, config.FORECAST_HORIZON,
        batch_size=config.BATCH_SIZE, normalize=config.NORMALIZE, shuffle=False
    )
    
    # Save scaler for later use (prediction, evaluation)
    if scaler is not None:
        scaler_path = config.MODEL_SAVE_PATH / 'scaler.pkl'
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        print(f"Scaler saved to {scaler_path}")
    
    # Create model
    print("\nCreating model...")
    model = create_model(config)
    
    # Train
    print("\nStarting training...")
    trained_model, train_losses, val_losses = train_model(
        model, train_loader, val_loader, config
    )
    
    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print("=" * 60)
    print(f"Best model: {config.MODEL_SAVE_PATH / 'best_model.pth'}")
    print(f"Scaler: {config.MODEL_SAVE_PATH / 'scaler.pkl'}")
    print(f"Training history: {config.RESULTS_SAVE_PATH / 'training_history.png'}")

