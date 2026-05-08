# Graph Attention Networks for Audio Interference Reduction

## Overview

This project explores Graph Attention Network (GAT)-based approaches for reducing audio interference (bleed) in a multi-microphone recording setup.

Unlike traditional source separation, the goal is not to separate completely independent sources from a single mixture. Instead, this project focuses on reducing unwanted leakage between microphones in a 3-source, 3-microphone environment.

Each microphone contains:
- Desired target source
- Interference/bleed from other nearby sources

The models learn to suppress interference while preserving the target signal.

---

# Project Structure

```text
Approach_1/
Approach_2/
Approach_3/

sample_outputs/

README.md
requirements.txt
.gitignore
```

---

# Approaches

## Approach 1 — Waveform Graph Model

- Operates directly on raw waveform inputs
- Uses Graph Attention Networks on multi-channel audio signals
- Learns interference reduction in the time domain

Main Files:
- `train.py`
- `test.py`
- `gat_audio_separation.py`

---

## Approach 2 — Spectrogram Graph Model

- Converts waveforms into spectrogram representations
- Applies GAT processing in the spectral domain
- Uses STFT/iSTFT reconstruction

Main Files:
- `train_spec_v3.py`
- `test_spec_v3.py`
- `model_spec_v2.py`

---

## Approach 3 — Frequency-Bin Graph Model

- Treats spectrogram frequency bins as graph nodes
- Models inter-frequency relationships using Graph Attention Networks
- Achieved the best overall performance among the explored approaches

Main Files:
- `train_freqbin_gat.py`
- `test_freqbin_gat.py`
- `model_freqbin_gat.py`

---

# Dataset

The project uses a simulated room acoustics dataset with:
- 3 microphones
- 3 audio sources
- Multi-channel mixed recordings
- Clean target signals for supervision

Training is performed on 1-second chunks, while testing is performed on full 10-second audio samples.

---

# Installation

Create a virtual environment and install dependencies:

```bash
pip install -r requirements.txt
```

---

# Training

## Approach 1

```bash
python train.py
```

## Approach 2

```bash
python train_spec_v3.py
```

## Approach 3

```bash
python train_freqbin_gat.py
```

---

# Testing

## Approach 1

```bash
python test.py
```

## Approach 2

```bash
python test_spec_v3.py
```

## Approach 3

```bash
python test_freqbin_gat.py
```

---

# Evaluation

The models are evaluated using:
- SI-SDR (Scale-Invariant Signal-to-Distortion Ratio)
- Spectrogram visualization
- Audio waveform comparison

Sample outputs include:
- Mixed audio
- Predicted clean audio
- Ground truth target audio
- Spectrogram plots

---

# Technologies Used

- Python
- PyTorch
- PyTorch Geometric
- NumPy
- Librosa
- Matplotlib

---

# Future Work

Potential future extensions include:
- Time-frequency-bin graph modeling
- Graph unlearning for source forgetting
- Real-world room acoustics adaptation
- Improved perceptual audio reconstruction

---

# Author

Santhosh Reddy - skata9@uic.edu
CS519 ML on Graphs
University of Illinois Chicago