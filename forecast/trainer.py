"""
Training utilities for time series forecasting models.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt
import os


def train_epoch(model, train_loader, criterion, optimizer, device, config):
    """
    Train the model for one epoch.
    
    Args:
        model: The model to train
        train_loader: DataLoader for training data
        criterion: Loss function
        optimizer: Optimizer
        device: Device to run on
        config: Configuration object
        
    Returns:
        Average training loss for the epoch
    """
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    for batch in tqdm(train_loader, desc='Training', leave=False):
        sequences = batch['sequences'].to(device)
        targets = batch['targets'].to(device)
        
        # Reshape for model: (batch_size, 1, seq_len)
        sequences = sequences.unsqueeze(1)
        targets = targets.unsqueeze(1)
        
        optimizer.zero_grad()
        predictions = model(sequences)
        loss = criterion(predictions, targets)
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)
        
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches if num_batches > 0 else 0.0


def validate(model, val_loader, criterion, device):
    """
    Validate the model.
    
    Args:
        model: The model to validate
        val_loader: DataLoader for validation data
        criterion: Loss function
        device: Device to run on
        
    Returns:
        Average validation loss
    """
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc='Validating', leave=False):
            sequences = batch['sequences'].to(device)
            targets = batch['targets'].to(device)
            
            sequences = sequences.unsqueeze(1)
            targets = targets.unsqueeze(1)
            
            predictions = model(sequences)
            loss = criterion(predictions, targets)
            
            total_loss += loss.item()
            num_batches += 1
    
    return total_loss / num_batches if num_batches > 0 else 0.0


def train_model(model, train_loader, val_loader, config):
    """
    Main training loop.
    
    Args:
        model: The model to train
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        config: Configuration object
        
    Returns:
        tuple: (trained_model, train_losses, val_losses)
    """
    device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(
        model.parameters(), 
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=config.REDUCE_LR_FACTOR, 
        patience=config.REDUCE_LR_PATIENCE, 
#        verbose=True
    )
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience_counter = 0
    
    # Create directories
    config.create_directories()
    
    print(f'Training on device: {device}')
    print(f'Model: {config.MODEL_TYPE}')
    print(f'Total parameters: {sum(p.numel() for p in model.parameters()):,}')
    print(f'Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}')
    
    for epoch in range(config.NUM_EPOCHS):
        print(f'\nEpoch {epoch+1}/{config.NUM_EPOCHS}')
        
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, config)
        train_losses.append(train_loss)
        
        # Validate
        val_loss = validate(model, val_loader, criterion, device)
        val_losses.append(val_loss)
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'config': config
            }
            model_path = config.MODEL_SAVE_PATH / 'best_model.pth'
            torch.save(checkpoint, model_path)
            print(f'✓ New best model saved (val_loss: {val_loss:.6f}, lr: {current_lr:.6f})')
        else:
            patience_counter += 1
        
        print(f'Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}')
        
        if patience_counter >= config.EARLY_STOPPING_PATIENCE:
            print(f'\nEarly stopping at epoch {epoch+1}')
            break
    
    # Plot training history
    plot_training_history(train_losses, val_losses, config)
    
    # Load best model
    model_path = config.MODEL_SAVE_PATH / 'best_model.pth'
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f'\nTraining complete!')
    print(f'Best validation loss: {best_val_loss:.6f}')
    print(f'Best model saved to: {model_path}')
    
    return model, train_losses, val_losses


def plot_training_history(train_losses, val_losses, config):
    """
    Plot and save training history.
    
    Args:
        train_losses: List of training losses
        val_losses: List of validation losses
        config: Configuration object
    """
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss', alpha=0.8, linewidth=2)
    plt.plot(val_losses, label='Validation Loss', alpha=0.8, linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)
    plt.title(f'Training History - {config.MODEL_TYPE}', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    plot_path = config.RESULTS_SAVE_PATH / 'training_history.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Training history saved to {plot_path}')

