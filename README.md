# Time Series Forecasting with PyTorch

A production-ready PyTorch-based time series forecasting project for multi-item time series where rows represent items and columns represent time intervals.

## Features

- **Multiple Model Architectures**: LSTM and Transformer-based models
- **Comprehensive Training Pipeline**: Early stopping, learning rate scheduling, checkpointing
- **Evaluation Metrics**: MSE, RMSE, MAE, R², MAPE
- **Visualization**: Training curves, prediction plots, evaluation charts
- **Configuration-Driven**: Centralized configuration management
- **Production-Ready**: Proper error handling, logging, and file organization

## Project Structure

```
ForecastProject/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── setup.py                     # Package installation script
├── config.py                    # Centralized configuration
├── train.py                     # Training script
├── predict.py                   # Prediction script
├── evaluate.py                  # Model evaluation script
├── forecast/                    # Main package directory
│   ├── __init__.py
│   ├── models.py               # Model architectures
│   ├── data_utils.py           # Data loading and preprocessing
│   ├── trainer.py              # Training utilities
│   └── metrics.py              # Evaluation metrics
├── models/                      # Saved model checkpoints
├── results/                     # Training results and plots
└── data/                        # Data directory
```

## Installation

1. Clone or download this repository

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. (Optional) Install the package in development mode:
```bash
pip install -e .
```

## Data Format

Input data should be a numpy array or CSV file with shape `(num_items, num_time_intervals)`:
- **Rows**: Items (e.g., products, locations, sensors)
- **Columns**: Time intervals (e.g., days, weeks, months)

Example:
```python
import numpy as np
data = np.array([
    [1.0, 1.2, 1.5, 1.3, ...],  # Item 1 over time
    [2.0, 2.1, 2.3, 2.2, ...],  # Item 2 over time
    ...
])
```

## Quick Start

### 1. Configuration

Edit `config.py` to adjust hyperparameters:
- Model type (LSTM or Transformer)
- Sequence length and forecast horizon
- Training parameters (batch size, learning rate, epochs)
- Data split ratios

### 2. Training

Train a model:
```bash
python train.py
```

The script will:
- Generate or load your data
- Split into train/validation/test sets
- Create and train the model
- Save the best model checkpoint and scaler
- Generate training history plots

### 3. Prediction

Make predictions on new data:
```bash
python predict.py
```

This will:
- Load the trained model
- Generate predictions
- Create visualization plots

### 4. Evaluation

Evaluate model performance:
```bash
python evaluate.py
```

This will:
- Load the model and test data
- Calculate evaluation metrics
- Generate evaluation plots

## Usage Examples

### Using Your Own Data

Modify `train.py` to load your data:

```python
# In train.py, replace the synthetic data generation with:
import pandas as pd
data = pd.read_csv('your_data.csv', index_col=0).values
```

### Custom Model Configuration

Edit `config.py`:

```python
class Config:
    MODEL_TYPE = 'LSTM'  # or 'Transformer'
    SEQUENCE_LENGTH = 30
    FORECAST_HORIZON = 10
    LSTM_HIDDEN_SIZE = 256
    # ... other parameters
```

### Programmatic Usage

```python
from forecast import TimeSeriesForecaster, TimeSeriesDataset
from forecast.data_utils import create_simple_dataloader
import numpy as np

# Create model
model = TimeSeriesForecaster(
    hidden_size=128,
    num_layers=2,
    forecast_horizon=5
)

# Load data
data = np.load('your_data.npy')

# Create data loader
train_loader, scaler = create_simple_dataloader(
    data, sequence_length=20, forecast_horizon=5,
    batch_size=32, normalize=True
)

# Train (use trainer module)
# ... training code ...
```

## Model Architectures

### LSTM Forecaster
- Multi-layer LSTM with optional bidirectional processing
- Fully connected layers for forecasting
- Configurable dropout for regularization

### Transformer Forecaster
- Transformer encoder with positional encoding
- Self-attention mechanism for capturing long-range dependencies
- Mean pooling for sequence representation

## Configuration Parameters

Key parameters in `config.py`:

- **Data**: `SEQUENCE_LENGTH`, `FORECAST_HORIZON`, `NORMALIZE`
- **Model**: `MODEL_TYPE`, `LSTM_HIDDEN_SIZE`, `LSTM_NUM_LAYERS`
- **Training**: `BATCH_SIZE`, `NUM_EPOCHS`, `LEARNING_RATE`
- **Regularization**: `LSTM_DROPOUT`, `WEIGHT_DECAY`, `GRAD_CLIP_NORM`
- **Early Stopping**: `EARLY_STOPPING_PATIENCE`, `REDUCE_LR_PATIENCE`

## Output Files

After training, you'll find:

- `models/best_model.pth`: Best model checkpoint
- `models/scaler.pkl`: Fitted scaler for normalization
- `results/training_history.png`: Training/validation loss curves
- `results/predictions.png`: Prediction visualizations
- `results/evaluation.png`: Evaluation plots

## Evaluation Metrics

The evaluation script calculates:
- **MSE**: Mean Squared Error
- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **R²**: Coefficient of Determination
- **MAPE**: Mean Absolute Percentage Error

## Requirements

- Python >= 3.8
- PyTorch >= 2.0.0
- NumPy >= 1.24.0
- scikit-learn >= 1.3.0
- matplotlib >= 3.7.0
- pandas >= 2.0.0
- tqdm >= 4.65.0

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Support

For issues and questions, please open an issue on the repository.

