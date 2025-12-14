"""
Evaluation metrics for time series forecasting.
"""

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def calculate_metrics(y_true, y_pred):
    """
    Calculate evaluation metrics for time series forecasting.
    
    Args:
        y_true: True values (numpy array)
        y_pred: Predicted values (numpy array)
        
    Returns:
        Dictionary of metrics: MSE, RMSE, MAE, R2, MAPE
    """
    # Flatten arrays for metric calculation
    y_true_flat = y_true.flatten()
    y_pred_flat = y_pred.flatten()
    
    # Calculate metrics
    mse = mean_squared_error(y_true_flat, y_pred_flat)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true_flat, y_pred_flat)
    r2 = r2_score(y_true_flat, y_pred_flat)
    
    # Calculate MAPE (Mean Absolute Percentage Error)
    # Avoid division by zero
    mask = np.abs(y_true_flat) > 1e-8
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_true_flat[mask] - y_pred_flat[mask]) / y_true_flat[mask])) * 100
    else:
        mape = np.nan
    
    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2,
        'MAPE': mape
    }


def print_metrics(metrics):
    """
    Print metrics in a formatted way.
    
    Args:
        metrics: Dictionary of metrics
    """
    print("\n" + "=" * 50)
    print("Evaluation Metrics")
    print("=" * 50)
    for metric_name, value in metrics.items():
        if metric_name == 'MAPE':
            print(f"{metric_name:>10}: {value:.4f}%")
        else:
            print(f"{metric_name:>10}: {value:.6f}")
    print("=" * 50)

