import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, MinMaxScaler


class TimeSeriesDataset(Dataset):
    """
    Dataset for time series where rows are items and columns are time intervals.
    Data shape: (num_items, num_time_intervals)
    """
    
    def __init__(self, data, sequence_length, forecast_horizon, 
                 normalize=True, scaler=None):
        """
        Args:
            data: numpy array of shape (num_items, num_time_intervals)
            sequence_length: number of past time steps to use as input
            forecast_horizon: number of future time steps to predict
            normalize: whether to normalize the data
            scaler: pre-fitted scaler (for test/validation sets)
        """
        self.data = data
        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon
        self.normalize = normalize
        
        # Normalize data
        if normalize:
            if scaler is None:
                self.scaler = StandardScaler()
                # Fit on all data (items x time)
                self.data_normalized = self.scaler.fit_transform(
                    data.T  # Transpose to (time, items) for fitting
                ).T  # Transpose back to (items, time)
            else:
                self.scaler = scaler
                self.data_normalized = self.scaler.transform(data.T).T
        else:
            self.data_normalized = data
            self.scaler = None
        
        # Create sequences
        self.sequences, self.targets = self._create_sequences()
        
    def _create_sequences(self):
        """Create input sequences and targets."""
        num_items, num_time = self.data_normalized.shape
        sequences = []
        targets = []
        
        for i in range(num_items):
            for t in range(num_time - self.sequence_length - self.forecast_horizon + 1):
                seq = self.data_normalized[i, t:t+self.sequence_length]
                target = self.data_normalized[i, 
                    t+self.sequence_length:t+self.sequence_length+self.forecast_horizon]
                sequences.append((i, seq))
                targets.append(target)
        
        return sequences, targets
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        item_idx, sequence = self.sequences[idx]
        target = self.targets[idx]
        
        return {
            'sequence': torch.FloatTensor(sequence),
            'target': torch.FloatTensor(target),
            'item_idx': item_idx
        }


def create_batch_collate_fn(num_items):
    """
    Custom collate function to batch sequences by item.
    Returns batches where all sequences are from the same item.
    """
    def collate_fn(batch):
        # Group by item index
        item_batches = {}
        for sample in batch:
            item_idx = sample['item_idx']
            if item_idx not in item_batches:
                item_batches[item_idx] = []
            item_batches[item_idx].append(sample)
        
        # Create batches
        sequences = []
        targets = []
        item_indices = []
        
        for item_idx, samples in item_batches.items():
            seq_batch = torch.stack([s['sequence'] for s in samples])
            target_batch = torch.stack([s['target'] for s in samples])
            
            sequences.append(seq_batch)
            targets.append(target_batch)
            item_indices.append(item_idx)
        
        # Stack all items: (num_items_in_batch, batch_size_per_item, seq_len)
        sequences = torch.stack(sequences)
        targets = torch.stack(targets)
        
        return {
            'sequences': sequences,
            'targets': targets,
            'item_indices': item_indices
        }
    
    return collate_fn


def create_simple_dataloader(data, sequence_length, forecast_horizon, 
                            batch_size=32, normalize=True, shuffle=True):
    """
    Simple dataloader that batches across items and time.
    """
    dataset = TimeSeriesDataset(data, sequence_length, forecast_horizon, normalize)
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=shuffle,
        collate_fn=lambda batch: {
            'sequences': torch.stack([b['sequence'] for b in batch]),
            'targets': torch.stack([b['target'] for b in batch]),
            'item_indices': torch.tensor([b['item_idx'] for b in batch])
        }
    )
    return dataloader, dataset.scaler

