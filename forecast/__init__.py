"""
Time Series Forecasting Package

A PyTorch-based time series forecasting package for multi-item time series
where rows represent items and columns represent time intervals.
"""

from .models import TimeSeriesForecaster, TransformerForecaster, PositionalEncoding
from .data_utils import TimeSeriesDataset, create_simple_dataloader, create_batch_collate_fn

__all__ = [
    'TimeSeriesForecaster',
    'TransformerForecaster',
    'PositionalEncoding',
    'TimeSeriesDataset',
    'create_simple_dataloader',
    'create_batch_collate_fn',
]

__version__ = '1.0.0'

