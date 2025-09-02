#!/usr/bin/env python3
"""
TSE Dataset Loader for PyTorch Training
Loads the generated TSE dataset for training Target Speaker Extraction models.
"""

import os
import pandas as pd
import torch
import torchaudio
import numpy as np
import yaml
from torch.utils.data import Dataset, DataLoader, random_split
from pathlib import Path
from typing import Dict, Tuple, Optional
import warnings

warnings.filterwarnings("ignore", category=UserWarning)


class TSEDataset(Dataset):
    """Dataset class for TSE training data."""
    
    def __init__(self, 
                 metadata_path: str,
                 split: str = "train",
                 sample_rate: int = 16000,
                 max_length: Optional[float] = None,
                 normalize: bool = True):
        """
        Initialize TSE dataset.
        
        Args:
            metadata_path: Path to metadata directory
            split: Dataset split ('train', 'validation', 'test')
            sample_rate: Target sample rate
            max_length: Maximum audio length in seconds (None = use original)
            normalize: Whether to normalize audio
        """
        self.metadata_path = Path(metadata_path)
        self.split = split
        self.sample_rate = sample_rate
        self.max_length = max_length
        self.normalize = normalize
        
        # Load metadata - handle relative paths from project root
        if not self.metadata_path.is_absolute():
            # If relative path, resolve from project root (two levels up from this file)
            project_root = Path(__file__).parent.parent.parent
            metadata_file = project_root / self.metadata_path / f"{split}_metadata.csv"
        else:
            metadata_file = self.metadata_path / f"{split}_metadata.csv"
            
        if not metadata_file.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_file}")
        
        self.metadata = pd.read_csv(metadata_file)
        print(f"Loaded {len(self.metadata)} samples for {split} split")
        
        # Validate audio files exist
        self._validate_files()
    
    def _validate_files(self):
        """Validate that all audio files exist."""
        missing_files = []
        
        for idx, row in self.metadata.iterrows():
            for col in ['mixture_path', 'target_path', 'reference_path']:
                if not os.path.exists(row[col]):
                    missing_files.append((idx, col, row[col]))
        
        if missing_files:
            print(f"Warning: {len(missing_files)} missing audio files found")
            # Remove samples with missing files
            valid_indices = []
            for idx, row in self.metadata.iterrows():
                if all(os.path.exists(row[col]) for col in ['mixture_path', 'target_path', 'reference_path']):
                    valid_indices.append(idx)
            
            self.metadata = self.metadata.iloc[valid_indices].reset_index(drop=True)
            print(f"Using {len(self.metadata)} valid samples")
    
    def _load_audio(self, path: str) -> torch.Tensor:
        """Load and preprocess audio file."""
        try:
            # Load audio
            waveform, sr = torchaudio.load(path)
            
            # Resample if necessary
            if sr != self.sample_rate:
                resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
                waveform = resampler(waveform)
            
            # Convert to mono if stereo
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)
            
            # Apply length constraint if specified
            if self.max_length is not None:
                max_samples = int(self.max_length * self.sample_rate)
                if waveform.shape[1] > max_samples:
                    waveform = waveform[:, :max_samples]
                elif waveform.shape[1] < max_samples:
                    # Pad with zeros
                    padding = max_samples - waveform.shape[1]
                    waveform = torch.nn.functional.pad(waveform, (0, padding))
            
            # Normalize if requested
            if self.normalize:
                waveform = waveform / (torch.max(torch.abs(waveform)) + 1e-8)
            
            return waveform.squeeze(0)  # Remove channel dimension
            
        except Exception as e:
            print(f"Error loading audio {path}: {e}")
            # Return silence as fallback
            length = int(self.max_length * self.sample_rate) if self.max_length else self.sample_rate
            return torch.zeros(length)
    
    def __len__(self) -> int:
        return len(self.metadata)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single sample."""
        row = self.metadata.iloc[idx]
        
        # Load audio files
        mixture = self._load_audio(row['mixture_path'])
        target = self._load_audio(row['target_path'])
        reference = self._load_audio(row['reference_path'])
        
        return {
            'mixture': mixture,
            'target': target,
            'reference': reference,
            'snr': torch.tensor(row['noise_snr'], dtype=torch.float32),
            'sample_id': row['unique_id']
        }


class TSEDataModule:
    """Data module for TSE training with train/val/test dataloaders."""
    
    def __init__(self, config: Dict):
        """
        Initialize data module.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.dataset_config = config['dataset']
        self.dataloader_config = config['dataloader']
        self.audio_config = config['audio']
        
        # Initialize datasets
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
    
    def setup(self):
        """Setup datasets."""
        # Load main config to get max_audio_length
        main_config_path = Path(__file__).parent.parent.parent / "config.yaml"
        try:
            with open(main_config_path, 'r') as f:
                main_config = yaml.safe_load(f)
            max_audio_length = main_config.get('max_audio_length', 3.0)
        except Exception as e:
            print(f"Warning: Could not load main config from {main_config_path}: {e}")
            print("Using default max_audio_length of 3.0 seconds")
            max_audio_length = 3.0
        
        # Resolve metadata path relative to project root
        metadata_path = self.dataset_config['metadata_path']
        if not Path(metadata_path).is_absolute():
            # Find project root (where config.yaml is located)
            current_dir = Path(__file__).parent
            while current_dir != current_dir.parent:
                if (current_dir / 'config.yaml').exists():
                    project_root = current_dir
                    break
                current_dir = current_dir.parent
            else:
                # Fallback: assume we're in training/dataset/ and go up two levels
                project_root = Path(__file__).parent.parent.parent
            
            metadata_path = str(project_root / metadata_path)
        
        common_args = {
            'metadata_path': metadata_path,
            'sample_rate': self.audio_config['sample_rate'],
            'max_length': max_audio_length,
            'normalize': True
        }
        
        # Create full datasets
        full_train_dataset = TSEDataset(split='train', **common_args)
        full_val_dataset = TSEDataset(split='validation', **common_args)
        full_test_dataset = TSEDataset(split='test', **common_args)
        
        # Apply subset if configured
        use_subset = self.dataloader_config.get('use_subset', False)
        subset_fraction = self.dataloader_config.get('subset_fraction', 1.0)
        
        if use_subset and subset_fraction < 1.0:
            # Calculate subset sizes
            train_subset_size = int(len(full_train_dataset) * subset_fraction)
            val_subset_size = int(len(full_val_dataset) * subset_fraction)
            test_subset_size = int(len(full_test_dataset) * subset_fraction)
            
            # Create subsets using random_split
            self.train_dataset, _ = random_split(
                full_train_dataset, 
                [train_subset_size, len(full_train_dataset) - train_subset_size]
            )
            self.val_dataset, _ = random_split(
                full_val_dataset, 
                [val_subset_size, len(full_val_dataset) - val_subset_size]
            )
            self.test_dataset, _ = random_split(
                full_test_dataset, 
                [test_subset_size, len(full_test_dataset) - test_subset_size]
            )
            
            print(f"Using subset: {subset_fraction*100:.1f}% of dataset")
            print(f"  Train: {train_subset_size}/{len(full_train_dataset)} samples")
            print(f"  Validation: {val_subset_size}/{len(full_val_dataset)} samples")
            print(f"  Test: {test_subset_size}/{len(full_test_dataset)} samples")
        else:
            # Use full datasets
            self.train_dataset = full_train_dataset
            self.val_dataset = full_val_dataset
            self.test_dataset = full_test_dataset
            print("Using full dataset")
    
    def train_dataloader(self) -> DataLoader:
        """Get training dataloader."""
        return DataLoader(
            self.train_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=self.dataloader_config['shuffle'],
            num_workers=self.dataloader_config['num_workers'],
            pin_memory=self.dataloader_config['pin_memory'],
            drop_last=self.dataloader_config['drop_last']
        )
    
    def val_dataloader(self) -> DataLoader:
        """Get validation dataloader."""
        return DataLoader(
            self.val_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=False,
            num_workers=self.dataloader_config['num_workers'],
            pin_memory=self.dataloader_config['pin_memory'],
            drop_last=False
        )
    
    def test_dataloader(self) -> DataLoader:
        """Get test dataloader."""
        return DataLoader(
            self.test_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=False,
            num_workers=self.dataloader_config['num_workers'],
            pin_memory=self.dataloader_config['pin_memory'],
            drop_last=False
        )
    
    def get_sample_batch(self, split: str = 'train', batch_size: int = 4) -> Dict[str, torch.Tensor]:
        """Get a sample batch for testing."""
        if split == 'train':
            dataset = self.train_dataset
        elif split == 'validation':
            dataset = self.val_dataset
        else:
            dataset = self.test_dataset
        
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        return next(iter(dataloader))


def test_dataset():
    """Test function to verify dataset loading."""
    import yaml
    
    # Load config
    config_path = os.path.join(os.path.dirname(__file__), '..', 'config', 'training_config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create data module
    data_module = TSEDataModule(config)
    data_module.setup()
    
    # Test sample loading
    print("Testing dataset loading...")
    sample_batch = data_module.get_sample_batch('train', batch_size=2)
    
    print(f"Batch shapes:")
    for key, value in sample_batch.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.shape}")
        else:
            print(f"  {key}: {value}")
    
    print("Dataset test completed successfully!")


if __name__ == "__main__":
    test_dataset()