"""
Configuration file for time series forecasting project.
"""

import os
from pathlib import Path


class Config:
    """Centralized configuration for the forecasting project."""
    
    # Data parameters
    SEQUENCE_LENGTH = 20  # Number of past time steps to use as input
    FORECAST_HORIZON = 5  # Number of future time steps to predict
    
    # Model parameters
    MODEL_TYPE = 'LSTM'  # 'LSTM' or 'Transformer'
    
    # LSTM parameters
    LSTM_HIDDEN_SIZE = 128
    LSTM_NUM_LAYERS = 2
    LSTM_DROPOUT = 0.2
    LSTM_BIDIRECTIONAL = False
    LSTM_INPUT_SIZE = 1
    
    # Transformer parameters
    TRANSFORMER_D_MODEL = 128
    TRANSFORMER_NHEAD = 8
    TRANSFORMER_NUM_LAYERS = 3
    TRANSFORMER_DROPOUT = 0.1
    TRANSFORMER_MAX_SEQ_LEN = 100
    
    # Training parameters
    BATCH_SIZE = 32
    NUM_EPOCHS = 100
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 0.0001
    GRAD_CLIP_NORM = 1.0
    
    # Data split
    TRAIN_SPLIT = 0.7
    VAL_SPLIT = 0.15
    TEST_SPLIT = 0.15
    
    # Training settings
    NORMALIZE = True
    EARLY_STOPPING_PATIENCE = 20
    REDUCE_LR_PATIENCE = 10
    REDUCE_LR_FACTOR = 0.5
    
    # Paths
    BASE_DIR = Path(__file__).parent
    MODEL_SAVE_PATH = BASE_DIR / 'models'
    RESULTS_SAVE_PATH = BASE_DIR / 'results'
    DATA_PATH = BASE_DIR / 'data'
    
    # Device
#    DEVICE = 'cuda'  # 'cuda' or 'cpu'
    DEVICE = 'cpu'  # 'cuda' or 'cpu'
    
    # Random seed
    RANDOM_SEED = 42
    
    @classmethod
    def create_directories(cls):
        """Create necessary directories if they don't exist."""
        cls.MODEL_SAVE_PATH.mkdir(parents=True, exist_ok=True)
        cls.RESULTS_SAVE_PATH.mkdir(parents=True, exist_ok=True)
        cls.DATA_PATH.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def validate(cls):
        """Validate configuration parameters."""
        assert cls.MODEL_TYPE in ['LSTM', 'Transformer'], \
            f"MODEL_TYPE must be 'LSTM' or 'Transformer', got {cls.MODEL_TYPE}"
        assert abs(cls.TRAIN_SPLIT + cls.VAL_SPLIT + cls.TEST_SPLIT - 1.0) < 1e-6, \
            "Train, validation, and test splits must sum to 1.0"
        assert cls.SEQUENCE_LENGTH > 0, "SEQUENCE_LENGTH must be positive"
        assert cls.FORECAST_HORIZON > 0, "FORECAST_HORIZON must be positive"
        assert cls.BATCH_SIZE > 0, "BATCH_SIZE must be positive"
        assert cls.NUM_EPOCHS > 0, "NUM_EPOCHS must be positive"

