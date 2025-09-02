#!/usr/bin/env python3
"""
TSE Dataset Generator for Cocktail Party Scenario
Generates mixture, target, and reference audio files for Target Speaker Extraction training.
Includes all functionality from shell script for complete dataset generation.
"""

import os
import sys
import random
import yaml
import pandas as pd
import numpy as np
import soundfile as sf
import librosa
from pathlib import Path
from tqdm import tqdm
import argparse
import tempfile
import shutil
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from typing import List, Tuple, Dict


class TSEDatasetGenerator:
    def __init__(self, config_path: str):
        """Initialize the TSE dataset generator with configuration."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.sample_rate = self.config['sample_rate']
        self.max_length = self.config['max_audio_length']
        self.max_samples = int(self.max_length * self.sample_rate)
        self.snr_range = self.config['snr_range']
        
        # Separate paths for audio and metadata
        self.audio_output_path = Path(self.config['audio_output_path'])
        self.metadata_output_path = Path(self.config['metadata_output_path'])
        
        # Check dependencies and setup
        self.check_dependencies()
        self.setup_directories()
        
        # Load audio file lists
        self.librispeech_files = self.load_librispeech_files()
        self.noise_files = self.load_noise_files()
        
        # Set number of parallel workers
        max_workers_config = self.config.get('max_workers')
        if max_workers_config is None:
            self.num_workers = mp.cpu_count()
        else:
            self.num_workers = min(mp.cpu_count(), max_workers_config)
    
    def check_dependencies(self):
        """Check if all required dependencies and directories exist."""
        print("Checking dependencies...")
        
        # Check input directories
        librispeech_path = Path(self.config['librispeech_path'])
        wham_noise_path = Path(self.config['wham_noise_path'])
        
        if not librispeech_path.exists():
            print(f"Error: LibriSpeech directory not found at {librispeech_path}")
            sys.exit(1)
        
        if not wham_noise_path.exists():
            print(f"Error: WHAM noise directory not found at {wham_noise_path}")
            sys.exit(1)
        
        # Check Python packages
        try:
            import numpy, pandas, soundfile, librosa, yaml, tqdm
            print("All Python dependencies found.")
        except ImportError as e:
            print(f"Missing Python package: {e}")
            print("Please run: pip3 install -r requirements.txt")
            sys.exit(1)
        
        # Check write permissions for output directory
        try:
            self.audio_output_path.mkdir(parents=True, exist_ok=True)
            test_file = self.audio_output_path / "test_write.tmp"
            test_file.touch()
            test_file.unlink()
            print("Output directory permissions verified.")
        except Exception as e:
            print(f"Error: Cannot write to output directory {self.audio_output_path}: {e}")
            sys.exit(1)
    
    def setup_directories(self):
        """Create necessary output directories."""
        # Create metadata directory (local)
        self.metadata_output_path.mkdir(parents=True, exist_ok=True)
        
        # Create audio directories (external)
        for split in ['train', 'validation', 'test']:
            for audio_type in ['mixture', 'target', 'reference']:
                dir_path = self.audio_output_path / split / audio_type
                dir_path.mkdir(parents=True, exist_ok=True)
        
        print(f"Audio files will be saved to: {self.audio_output_path}")
        print(f"Metadata files will be saved to: {self.metadata_output_path}")
    
    def load_librispeech_files(self) -> Dict[str, List[str]]:
        """Load LibriSpeech audio file paths for each split."""
        files = {'train': [], 'validation': [], 'test': []}
        
        for split, subsets in self.config['librispeech_subsets'].items():
            for subset in subsets:
                subset_path = Path(self.config['librispeech_path']) / subset
                if subset_path.exists():
                    # Find all .flac files recursively
                    flac_files = list(subset_path.rglob("*.flac"))
                    files[split].extend([str(f) for f in flac_files])
        
        return files
    
    def load_noise_files(self) -> Dict[str, List[str]]:
        """Load WHAM noise file paths for each split."""
        files = {'train': [], 'validation': [], 'test': []}
        
        for split, subset in self.config['wham_subsets'].items():
            noise_path = Path(self.config['wham_noise_path']) / subset
            if noise_path.exists():
                wav_files = list(noise_path.rglob("*.wav"))
                files[split].extend([str(f) for f in wav_files])
        
        return files
    
    def load_and_normalize_audio(self, file_path: str) -> np.ndarray:
        """Load audio file and normalize to target sample rate and length."""
        try:
            audio, sr = librosa.load(file_path, sr=self.sample_rate)
            
            # Pad or truncate to max_samples
            if len(audio) < self.max_samples:
                # Pad with silence
                audio = np.pad(audio, (0, self.max_samples - len(audio)))
            else:
                # Truncate
                audio = audio[:self.max_samples]
            
            return audio
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return np.zeros(self.max_samples)
    
    def load_reference_audio(self, file_path: str) -> np.ndarray:
        """Load reference audio with special handling - keep original length if < 10s, truncate if > 10s."""
        try:
            audio, sr = librosa.load(file_path, sr=self.sample_rate)
            
            # For reference audio: keep original length if shorter than max, truncate if longer
            if len(audio) > self.max_samples:
                # Truncate to max_samples
                audio = audio[:self.max_samples]
            # If shorter than max_samples, keep original length (no padding)
            
            return audio
        except Exception as e:
            print(f"Error loading reference audio {file_path}: {e}")
            return np.zeros(int(self.sample_rate))  # Return 1 second of silence as fallback
    
    @staticmethod
    def _load_and_normalize_audio_static(file_path: str, sample_rate: int, max_samples: int) -> np.ndarray:
        """Static version of load_and_normalize_audio for multiprocessing."""
        try:
            audio, sr = librosa.load(file_path, sr=sample_rate)
            
            # Pad or truncate to max_samples
            if len(audio) < max_samples:
                # Pad with silence
                audio = np.pad(audio, (0, max_samples - len(audio)))
            else:
                # Truncate
                audio = audio[:max_samples]
            
            return audio
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return np.zeros(max_samples)
    
    @staticmethod
    def _load_reference_audio_static(file_path: str, sample_rate: int, max_samples: int) -> np.ndarray:
        """Static version of load_reference_audio for multiprocessing."""
        try:
            audio, sr = librosa.load(file_path, sr=sample_rate)
            
            # For reference audio: keep original length if shorter than max, truncate if longer
            if len(audio) > max_samples:
                # Truncate to max_samples
                audio = audio[:max_samples]
            # If shorter than max_samples, keep original length (no padding)
            
            return audio
        except Exception as e:
            print(f"Error loading reference audio {file_path}: {e}")
            return np.zeros(int(sample_rate))  # Return 1 second of silence as fallback
    
    @staticmethod
    def _add_noise_with_snr_static(clean_audio: np.ndarray, noise_audio: np.ndarray, 
                                  target_snr_db: float) -> np.ndarray:
        """Static version of add_noise_with_snr for multiprocessing."""
        # Calculate RMS of clean audio and noise
        clean_rms = np.sqrt(np.mean(clean_audio ** 2))
        noise_rms = np.sqrt(np.mean(noise_audio ** 2))
        
        # Calculate noise scaling factor for target SNR
        snr_linear = 10 ** (target_snr_db / 20)
        noise_scale = clean_rms / (noise_rms * snr_linear)
        
        # Scale and add noise
        scaled_noise = noise_audio * noise_scale
        noisy_audio = clean_audio + scaled_noise
        
        return noisy_audio
    
    def add_noise_with_snr(self, clean_audio: np.ndarray, noise_audio: np.ndarray, 
                          target_snr_db: float) -> np.ndarray:
        """Add noise to clean audio with specified SNR."""
        # Calculate RMS of clean audio and noise
        clean_rms = np.sqrt(np.mean(clean_audio ** 2))
        noise_rms = np.sqrt(np.mean(noise_audio ** 2))
        
        # Calculate noise scaling factor for target SNR
        snr_linear = 10 ** (target_snr_db / 20)
        noise_scale = clean_rms / (noise_rms * snr_linear)
        
        # Scale and add noise
        scaled_noise = noise_audio * noise_scale
        noisy_audio = clean_audio + scaled_noise
        
        return noisy_audio
    
    def generate_sample_worker(self, args_tuple) -> Dict:
        """Worker function for parallel sample generation."""
        split, sample_id, config, librispeech_files, noise_files = args_tuple
        
        # Set random seed for reproducibility per worker
        # Use a safe seed value within valid range
        split_hash = abs(hash(split)) % (2**31)  # Ensure positive and within range
        seed_value = (sample_id + split_hash) % (2**32 - 1)
        random.seed(seed_value)
        np.random.seed(seed_value)
        
        try:
            return self._generate_single_sample(split, sample_id, config, librispeech_files, noise_files)
        except Exception as e:
            print(f"Error in worker for sample {sample_id}: {e}")
            return None
    
    def _generate_single_sample(self, split: str, sample_id: int, config: dict, 
                               librispeech_files: List[str], noise_files: List[str]) -> Dict:
        """Generate a single TSE training sample (worker function)."""
        # Initialize parameters from config
        sample_rate = config['sample_rate']
        max_length = config['max_audio_length']
        max_samples = int(max_length * sample_rate)
        snr_range = config['snr_range']
        audio_output_path = Path(config['audio_output_path'])
        
        # Select two different speakers randomly
        available_files = librispeech_files.copy()
        random.shuffle(available_files)
        
        # Find files from different speakers
        target_file = None
        other_file = None
        reference_file = None
        
        # Group files by speaker ID (assuming LibriSpeech naming convention)
        speaker_files = {}
        for file_path in available_files:
            speaker_id = Path(file_path).name.split('-')[0]
            if speaker_id not in speaker_files:
                speaker_files[speaker_id] = []
            speaker_files[speaker_id].append(file_path)
        
        # Select target speaker with at least 2 utterances
        target_speaker_candidates = [sid for sid, files in speaker_files.items() if len(files) >= 2]
        if not target_speaker_candidates:
            raise ValueError("Not enough speakers with multiple utterances")
        
        target_speaker = random.choice(target_speaker_candidates)
        target_files = speaker_files[target_speaker]
        
        # Select target and reference from same speaker
        target_file = random.choice(target_files)
        reference_candidates = [f for f in target_files if f != target_file]
        reference_file = random.choice(reference_candidates)
        
        # Select other speaker
        other_speakers = [sid for sid in speaker_files.keys() if sid != target_speaker]
        if not other_speakers:
            raise ValueError("Not enough different speakers")
        
        other_speaker = random.choice(other_speakers)
        other_file = random.choice(speaker_files[other_speaker])
        
        # Select noise file
        noise_file = random.choice(noise_files)
        
        # Load audio files using static methods
        target_audio = self._load_and_normalize_audio_static(target_file, sample_rate, max_samples)
        other_audio = self._load_and_normalize_audio_static(other_file, sample_rate, max_samples)
        reference_audio = self._load_reference_audio_static(reference_file, sample_rate, max_samples)
        noise_audio = self._load_and_normalize_audio_static(noise_file, sample_rate, max_samples)
        
        # Create mixture (target + other speaker)
        mixture_clean = target_audio + other_audio
        
        # Add noise with random SNR
        snr_db = random.uniform(snr_range[0], snr_range[1])
        mixture_noisy = self._add_noise_with_snr_static(mixture_clean, noise_audio, snr_db)
        
        # Generate unique filenames
        mixture_filename = f"{sample_id:06d}_mixture.wav"
        target_filename = f"{sample_id:06d}_target.wav"
        reference_filename = f"{sample_id:06d}_reference.wav"
        
        # Save audio files to external directory
        mixture_path = audio_output_path / split / "mixture" / mixture_filename
        target_path = audio_output_path / split / "target" / target_filename
        reference_path = audio_output_path / split / "reference" / reference_filename
        
        sf.write(mixture_path, mixture_noisy, sample_rate)
        sf.write(target_path, target_audio, sample_rate)
        sf.write(reference_path, reference_audio, sample_rate)
        
        # Return metadata with absolute paths for audio files
        return {
            'unique_id': f"{split}_{sample_id:06d}",
            'mixture_path': str(mixture_path),
            'target_path': str(target_path),
            'other_speaker_path': other_file,
            'noise_path': noise_file,
            'reference_path': str(reference_path),
            'noise_snr': round(snr_db, 2)
        }
    
    def generate_dataset(self, split: str):
        """Generate complete dataset for a given split using parallel processing."""
        print(f"Generating {split} dataset with {self.num_workers} workers...")
        
        num_samples = self.config['dataset_sizes'][split]
        
        # Prepare arguments for parallel processing
        args_list = []
        for i in range(num_samples):
            args_tuple = (split, i, self.config, self.librispeech_files[split], self.noise_files[split])
            args_list.append(args_tuple)
        
        # Generate samples in parallel
        metadata_list = []
        
        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            # Submit all tasks
            future_to_id = {executor.submit(self.generate_sample_worker, args): i for i, args in enumerate(args_list)}
            
            # Collect results with progress bar
            with tqdm(total=num_samples, desc=f"Generating {split} samples") as pbar:
                for future in as_completed(future_to_id):
                    sample_id = future_to_id[future]
                    try:
                        result = future.result()
                        if result is not None:
                            metadata_list.append(result)
                    except Exception as e:
                        print(f"Error generating sample {sample_id}: {e}")
                    finally:
                        pbar.update(1)
        
        # Save metadata to local directory
        metadata_df = pd.DataFrame(metadata_list)
        metadata_path = self.metadata_output_path / f"{split}_metadata.csv"
        metadata_df.to_csv(metadata_path, index=False)
        
        print(f"Generated {len(metadata_list)} samples for {split}")
        print(f"Metadata saved to {metadata_path}")
    
    def generate_all_datasets(self):
        """Generate all datasets (train, validation, test)."""
        print("Starting TSE dataset generation...")
        print(f"Using {self.num_workers} parallel workers")
        print("=" * 50)
        
        import time
        start_time = time.time()
        
        for split in ['train', 'validation', 'test']:
            split_start = time.time()
            self.generate_dataset(split)
            split_time = time.time() - split_start
            print(f"{split.capitalize()} dataset completed in {split_time:.1f} seconds")
        
        # Clean up any temporary files
        self.cleanup_temp_files()
        
        total_time = time.time() - start_time
        print(f"\nDataset generation completed in {total_time:.1f} seconds!")
        print(f"Audio files saved to: {self.audio_output_path}")
        print(f"Metadata files saved to: {self.metadata_output_path}")
        
        # Show final summary
        self.show_summary()
    
    def cleanup_temp_files(self):
        """Remove any temporary files from metadata directory."""
        temp_patterns = ['*_librispeech_files.txt', '*_noise_files.txt']
        removed_count = 0
        
        for pattern in temp_patterns:
            temp_files = list(self.metadata_output_path.glob(pattern))
            for temp_file in temp_files:
                temp_file.unlink()
                removed_count += 1
        
        if removed_count > 0:
            print(f"Cleaned up {removed_count} temporary files.")
    
    def show_summary(self):
        """Show summary of generated datasets."""
        print("\nDataset Summary:")
        print("-" * 30)
        
        total_samples = 0
        for split in ['train', 'validation', 'test']:
            metadata_file = self.metadata_output_path / f"{split}_metadata.csv"
            if metadata_file.exists():
                df = pd.read_csv(metadata_file)
                samples = len(df)
                total_samples += samples
                print(f"{split.capitalize()}: {samples} samples")
        
        print(f"Total: {total_samples} samples")
        
        # Estimate storage size
        estimated_size_gb = (total_samples * 3 * self.max_length * self.sample_rate * 2) / (1024**3)  # 3 files per sample, 2 bytes per sample
        print(f"Estimated storage: {estimated_size_gb:.1f} GB")


def main():
    parser = argparse.ArgumentParser(description="Generate TSE dataset for cocktail party scenario")
    parser.add_argument("--config", default="config.yaml", help="Path to configuration file")
    parser.add_argument("--split", choices=['train', 'validation', 'test', 'all'], 
                       default='all', help="Which dataset split to generate")
    parser.add_argument("--check-deps", action="store_true", help="Check dependencies only")
    parser.add_argument("--workers", type=int, help="Number of parallel workers (default: use all CPU cores)")
    
    args = parser.parse_args()
    
    # Check if config file exists
    if not os.path.exists(args.config):
        print(f"Error: Configuration file not found: {args.config}")
        sys.exit(1)
    
    # Initialize generator
    try:
        generator = TSEDatasetGenerator(args.config)
        
        # Override number of workers if specified
        if args.workers:
            generator.num_workers = min(args.workers, mp.cpu_count())
            print(f"Using {generator.num_workers} workers (specified via command line)")
            
    except Exception as e:
        print(f"Error initializing generator: {e}")
        sys.exit(1)
    
    # Check dependencies only
    if args.check_deps:
        print("Dependencies check completed successfully.")
        return
    
    # Generate datasets
    try:
        if args.split == 'all':
            generator.generate_all_datasets()
        else:
            generator.generate_dataset(args.split)
            generator.cleanup_temp_files()
    except KeyboardInterrupt:
        print("\nGeneration interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"Error during generation: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()