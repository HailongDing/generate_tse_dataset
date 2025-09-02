# TSE Dataset Generator

Generates audio datasets for Target Speaker Extraction (TSE) training. Creates mixture audio (2 speakers + noise), target audio (clean target speaker), and reference audio (different utterance from target speaker).

## Requirements

- Python 3.6+
- LibriSpeech dataset at `/data/LibriSpeech`
- WHAM noise dataset at `/data/wham_noise`

## Quick Start

```bash
# Install dependencies
pip3 install -r requirements.txt

# Generate dataset
python3 generate_tse_dataset.py

# Verify results
python3 training/verify_dataset.py
```

## Usage Options

```bash
# Generate specific split
python3 generate_tse_dataset.py --split train

# Control parallel processing
python3 generate_tse_dataset.py --workers 4

# Check dependencies only
python3 generate_tse_dataset.py --check-deps
```

## Configuration

Edit `config.yaml` for:
- Dataset paths and sizes (default: 10k/3k/1k samples)
- Audio parameters (8kHz, 3s length, 0-20dB SNR)
- Parallel processing workers

Audio files → `/data/tse_audio_dataset/`, Metadata → `./metadata/`

## Output

**Structure:**
- Audio: `/data/tse_audio_dataset/{train,validation,test}/{mixture,target,reference}/`
- Metadata: `./metadata/{train,validation,test}_metadata.csv`

**Format:**
- 3-second audio files (24k samples at 8kHz)
- Normalized to [-1, 1] range
- CSV metadata with absolute paths and SNR values

## Verification

```bash
python3 training/verify_dataset.py
```

Checks dataset loading, file existence, audio properties, and PyTorch integration.

## Troubleshooting

- **Missing datasets**: Update paths in `config.yaml`
- **Dependencies**: Run `pip3 install -r requirements.txt`
- **Storage**: Ensure sufficient space in `/data/tse_audio_dataset/`
- **Performance**: Use `--workers N` to control parallel processing
- **Paths**: Run from project root directory