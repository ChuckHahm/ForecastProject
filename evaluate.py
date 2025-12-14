"""
Evaluation script for time series forecasting models.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from config import Config
from forecast.models import TimeSeriesForecaster, TransformerForecaster
from forecast.data_utils import create_simple_dataloader
from forecast.metrics import calculate_metrics, print_metrics
from predict import load_model, load_scaler


def evaluate_model(config, test_data, device='cpu'):
    """
    Evaluate model on test data.
    
    Args:
        config: Configuration object
        test_data: Test data, shape (num_items, num_time_intervals)
        device: Device to run on
        
    Returns:
        tuple: (metrics_dict, predictions_array, targets_array)
    """
    # Load model and scaler
    model, checkpoint = load_model(config, device)
    scaler = load_scaler(config)
    
    # Create test loader
    test_loader, _ = create_simple_dataloader(
        test_data, config.SEQUENCE_LENGTH, config.FORECAST_HORIZON,
        batch_size=32, normalize=config.NORMALIZE, shuffle=False
    )
    
    # Get predictions
    model.eval()
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for batch in test_loader:
            sequences = batch['sequences'].to(device)
            targets = batch['targets'].to(device)
            
            sequences = sequences.unsqueeze(1)
            targets = targets.unsqueeze(1)
            
            predictions = model(sequences)
            
            all_predictions.append(predictions.cpu().numpy())
            all_targets.append(targets.cpu().numpy())
    
    # Concatenate all predictions and targets
    predictions = np.concatenate(all_predictions, axis=0)
    targets = np.concatenate(all_targets, axis=0)
    
    # Denormalize if scaler is available
    if scaler is not None:
        # Reshape for denormalization
        num_samples, num_items, forecast_horizon = predictions.shape
        predictions_flat = predictions.reshape(-1, forecast_horizon)
        targets_flat = targets.reshape(-1, forecast_horizon)
        
        # Denormalize (this is a simplified approach)
        # In practice, you might need to handle this more carefully
        # depending on how normalization was done
        pass  # For now, keep normalized values for metric calculation
    
    # Calculate metrics
    metrics = calculate_metrics(targets, predictions)
    
    return metrics, predictions, targets


def plot_evaluation(predictions, targets, config, save_path=None):
    """
    Plot evaluation results.
    
    Args:
        predictions: Predicted values
        targets: True values
        config: Configuration object
        save_path: Path to save the plot
    """
    # Flatten for plotting
    pred_flat = predictions.flatten()
    target_flat = targets.flatten()
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Scatter plot: predicted vs actual
    ax1 = axes[0]
    ax1.scatter(target_flat, pred_flat, alpha=0.5, s=20)
    min_val = min(target_flat.min(), pred_flat.min())
    max_val = max(target_flat.max(), pred_flat.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    ax1.set_xlabel('True Values', fontsize=11)
    ax1.set_ylabel('Predicted Values', fontsize=11)
    ax1.set_title('Predicted vs True Values', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Residual plot
    ax2 = axes[1]
    residuals = target_flat - pred_flat
    ax2.scatter(pred_flat, residuals, alpha=0.5, s=20)
    ax2.axhline(y=0, color='r', linestyle='--', linewidth=2)
    ax2.set_xlabel('Predicted Values', fontsize=11)
    ax2.set_ylabel('Residuals', fontsize=11)
    ax2.set_title('Residual Plot', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Evaluation plots saved to {save_path}")
    plt.close()


if __name__ == '__main__':
    config = Config()
    config.create_directories()
    device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')
    
    # Load or generate test data
    # For demonstration, using synthetic data
    print("Generating test data...")
    np.random.seed(42)
    test_data = np.random.randn(10, 50)
    # Add some pattern
    for i in range(10):
        trend = np.linspace(0, 1, 50)
        seasonality = 0.3 * np.sin(2 * np.pi * np.arange(50) / 12)
        test_data[i] += trend + seasonality
    
    # Evaluate
    print("Evaluating model...")
    metrics, predictions, targets = evaluate_model(config, test_data, device)
    
    # Print metrics
    print_metrics(metrics)
    
    # Plot evaluation
    plot_path = config.RESULTS_SAVE_PATH / 'evaluation.png'
    plot_evaluation(predictions, targets, config, save_path=plot_path)
    
    print(f"\nEvaluation complete!")
    print(f"Results saved to: {plot_path}")

