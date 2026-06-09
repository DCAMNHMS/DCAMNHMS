# HMS Harmful Brain Activity Classification

## Dual-Stream Contrastive-Fusion Framework

A dual-stream EEG classification framework that jointly models **STFT spectrograms** and **raw waveforms** to classify six harmful brain activity patterns: Seizure, LPD, GPD, LRDA, GRDA, Other.

---

## Repository Structure

```
git_code/
├── README.md
├── dataset.ipynb   ← data exploration + STFT caching
├── model.ipynb     ← full model architecture + loss functions
├── train.ipynb     ← training pipeline
└── pred.ipynb      ← inference + submission
```

---

## Model Overview

| Component | Detail |
|-----------|--------|
| Spectrogram branch | Frozen DINOv2 ViT-B/14 → linear projection (768 → 128) |
| Waveform branch | Pre-LN Transformer (4 layers, 4 heads) → GAP (→ 128) |
| Cross-modal alignment | Symmetric InfoNCE loss `ℒ₁` |
| Fusion | Attention-Mamba (Mamba SSM → 4-head self-attention → GAP) |
| Representation shaping | Label-guided contrastive loss `ℒ₂` |
| Classification | Linear head (128 → 6) trained with KL divergence |
| Training objective | `ℒ = ℒ_KL + α·ℒ₁ + β·ℒ₂` |

### Input Modalities

| Modality | Processing |
|----------|-----------|
| Spectrogram | 50-s EEG → STFT → 4-region 2×2 grid → viridis colormap → 224×224 RGB |
| Waveform | 10-s EEG → bandpass (0.5–40 Hz) + 50 Hz notch → 16 bipolar derivations → 2000 samples |

---

## Installation

```bash
pip install torch torchvision torchaudio
pip install transformers
pip install scipy numpy pandas pyarrow pillow tqdm scikit-learn
```

---

## Dataset

Download the dataset from [HMS Harmful Brain Activity Classification (Kaggle)](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification) and place it under `data/`.

---

## Workflow

### 1. Pre-compute STFT Spectrograms

Open and run `dataset.ipynb`. This caches spectrogram PNGs to `data/spec_stft_cache/`, which speeds up subsequent training.

### 2. Inspect Model Architecture

Open `model.ipynb` to review all model components and run the sanity check cell.

### 3. Train

Open and run `train.ipynb`. The best checkpoint is saved as `best_model.pth`.

### 4. Inference

Open and run `pred.ipynb`. Loads `best_model.pth` and writes `submission.csv`.

---

## EEG Preprocessing

### Spectrogram (50 s window)

```
Raw EEG (200 Hz)
  └─ 50-s segment centred on annotation
  └─ STFT per bipolar derivation (nperseg=200, noverlap=190)
  └─ Power spectrum, 0.5–40 Hz, log1p
  └─ Average within each of 4 regions (LL, RL, LP, RP)
  └─ Global min-max normalisation across regions
  └─ Render with viridis → 2×2 grid → resize to 224×224 RGB
```

### Waveform (10 s window)

```
Raw EEG (200 Hz)
  └─ 10-s segment centred on annotation
  └─ 50 Hz notch filter (Q=35)
  └─ 4th-order Butterworth bandpass 0.5–40 Hz
  └─ 16 bipolar derivations → shape (16, 2000)
```

### Bipolar Montage

| Region | Derivations |
|--------|-------------|
| LL | Fp1–F7, F7–T3, T3–T5, T5–O1 |
| RL | Fp2–F8, F8–T4, T4–T6, T6–O2 |
| LP | Fp1–F3, F3–C3, C3–P3, P3–O1 |
| RP | Fp2–F4, F4–C4, C4–P4, P4–O2 |
