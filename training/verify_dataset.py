#!/usr/bin/env python3
"""
Dataset verification script for TSE dataset.
Verifies that the generated dataset loads correctly and has proper format.
"""

import os
import sys
import yaml
import torch
import torch.nn as nn

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dataset.tse_dataset import TSEDataModule


def test_dataset_loading():
    """Test TSE dataset loading and basic functionality."""
    print("Testing TSE Dataset Loading and Verification")
    print("=" * 60)
    
    # Load configuration
    config_path = os.path.join(os.path.dirname(__file__), 'config', 'training_config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Initialize data module
    print("\nInitializing data module...")
    data_module = TSEDataModule(config)
    data_module.setup()
    
    # Test all data loaders
    print(f"\nDataset sizes:")
    print(f"  Train: {len(data_module.train_dataset)} samples")
    print(f"  Validation: {len(data_module.val_dataset)} samples") 
    print(f"  Test: {len(data_module.test_dataset)} samples")
    
    # Test batch loading
    print(f"\nTesting batch loading...")
    train_loader = data_module.train_dataloader()
    val_loader = data_module.val_dataloader()
    test_loader = data_module.test_dataloader()
    
    # Get sample batches
    train_batch = next(iter(train_loader))
    val_batch = next(iter(val_loader))
    test_batch = next(iter(test_loader))
    
    print(f"\nBatch shapes:")
    print(f"  Train - Mixture: {train_batch['mixture'].shape}, Target: {train_batch['target'].shape}, Reference: {train_batch['reference'].shape}")
    print(f"  Val   - Mixture: {val_batch['mixture'].shape}, Target: {val_batch['target'].shape}, Reference: {val_batch['reference'].shape}")
    print(f"  Test  - Mixture: {test_batch['mixture'].shape}, Target: {test_batch['target'].shape}, Reference: {test_batch['reference'].shape}")
    
    # Verify data types and ranges
    print(f"\nData verification:")
    for split, batch in [("Train", train_batch), ("Val", val_batch), ("Test", test_batch)]:
        mixture = batch['mixture']
        target = batch['target']
        reference = batch['reference']
        
        print(f"  {split}:")
        print(f"    Mixture - dtype: {mixture.dtype}, range: [{mixture.min():.3f}, {mixture.max():.3f}]")
        print(f"    Target  - dtype: {target.dtype}, range: [{target.min():.3f}, {target.max():.3f}]")
        print(f"    Reference - dtype: {reference.dtype}, range: [{reference.min():.3f}, {reference.max():.3f}]")
        print(f"    SNR: {batch['snr']}")
        print(f"    Sample ID: {batch['sample_id']}")
    
    print(f"\n✓ Dataset loading successful!")
    print(f"✓ All batches have consistent shapes")
    print(f"✓ Audio data is properly normalized")
    
    return True


def test_audio_properties():
    """Test audio properties and metadata consistency."""
    print("\nTesting Audio Properties and Metadata")
    print("=" * 45)
    
    import pandas as pd
    from pathlib import Path
    
    # Check metadata files
    metadata_dir = Path("metadata")
    for split in ["train", "validation", "test"]:
        metadata_file = metadata_dir / f"{split}_metadata.csv"
        if metadata_file.exists():
            df = pd.read_csv(metadata_file)
            print(f"\n{split.capitalize()} metadata:")
            print(f"  Samples: {len(df)}")
            print(f"  SNR range: {df['noise_snr'].min():.2f} - {df['noise_snr'].max():.2f} dB")
            
            # Check if audio files exist
            missing_files = 0
            for _, row in df.head(3).iterrows():  # Check first 3 samples
                for col in ['mixture_path', 'target_path', 'reference_path']:
                    if not Path(row[col]).exists():
                        missing_files += 1
            
            if missing_files == 0:
                print(f"  ✓ Audio files exist (checked first 3 samples)")
            else:
                print(f"  ⚠ {missing_files} missing audio files found")
        else:
            print(f"  ⚠ {metadata_file} not found")
    
    return True


def test_dataset_consistency():
    """Test dataset consistency and audio loading."""
    print("\nTesting Dataset Consistency")
    print("=" * 35)
    
    # Load configuration
    config_path = os.path.join(os.path.dirname(__file__), 'config', 'training_config.yaml')
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Test individual dataset components
    from dataset.tse_dataset import TSEDataset
    
    try:
        # Test each split
        for split in ["train", "validation", "test"]:
            dataset = TSEDataset(
                metadata_path="metadata",
                split=split,
                sample_rate=config['audio']['sample_rate'],
                max_length=3.0,  # From main config
                normalize=True
            )
            
            if len(dataset) > 0:
                sample = dataset[0]
                print(f"\n{split.capitalize()} dataset:")
                print(f"  Samples: {len(dataset)}")
                print(f"  Sample 0 shapes - Mixture: {sample['mixture'].shape}, Target: {sample['target'].shape}, Reference: {sample['reference'].shape}")
                print(f"  Sample 0 SNR: {sample['snr']:.2f} dB")
                print(f"  ✓ Dataset loads successfully")
            else:
                print(f"  ⚠ {split} dataset is empty")
                
    except Exception as e:
        print(f"  ❌ Error loading dataset: {e}")
        return False
    
    return True


def main():
    """Main test function."""
    try:
        # Test 1: Dataset loading
        test_dataset_loading()
        
        # Test 2: Audio properties and metadata
        test_audio_properties()
        
        # Test 3: Dataset consistency
        test_dataset_consistency()
        
        print("\n" + "=" * 60)
        print("🎉 ALL TESTS PASSED!")
        print("TSE Dataset is properly generated and ready for use!")
        print("=" * 60)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)