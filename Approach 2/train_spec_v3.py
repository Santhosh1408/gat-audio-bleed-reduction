import copy
import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from model_spec_v2 import (
    SpectrogramGATAudioSeparation,
    build_loss_fn,
    get_mps_device,
    si_sdr_loss,
)

# =========================================================
# Config
# =========================================================
XTRAIN_PATH = "/Users/santhoshreddy/ml-graphs-project/data/Xtrain.npy"
YTRAIN_PATH = "/Users/santhoshreddy/ml-graphs-project/data/Ytrain.npy"

ARTIFACT_DIR = "spec_artifacts_v3"
CHUNK_INDEX_PATH = os.path.join(ARTIFACT_DIR, "spec_chunk_index_v3.npz")
CHECKPOINT_PATH = os.path.join(ARTIFACT_DIR, "best_spec_model_v3.pt")

TRAIN_SEGMENT_LENGTH = 22050  # 1 second
BATCH_SIZE = 16
LR = 3e-4
MAX_EPOCHS = 1000
EARLY_STOPPING_PATIENCE = 8
MIN_DELTA = 1e-4
NUM_WORKERS = 0
SEED = 42

# Number of random training chunks to draw per epoch
SAMPLES_PER_EPOCH = 2000

# Keep your required loss weighting
MRSTFT_WEIGHT = 0.95
SISDR_WEIGHT = 0.05


# =========================================================
# Utils
# =========================================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def load_npy_data(x_path: str, y_path: str):
    if not os.path.exists(x_path):
        raise FileNotFoundError(f"Xtrain file not found: {x_path}")
    if not os.path.exists(y_path):
        raise FileNotFoundError(f"Ytrain file not found: {y_path}")

    X = np.load(x_path).astype(np.float32)
    Y = np.load(y_path).astype(np.float32)

    if X.shape != Y.shape:
        raise ValueError(f"X and Y must have same shape. Got X={X.shape}, Y={Y.shape}")

    return X, Y


def ensure_exact_length(arr: np.ndarray, target_length: int) -> np.ndarray:
    current_length = arr.shape[-1]
    if current_length > target_length:
        return arr[:, :target_length]
    if current_length < target_length:
        pad_amount = target_length - current_length
        return np.pad(arr, ((0, 0), (0, pad_amount)), mode="constant")
    return arr


# =========================================================
# Dataset
# =========================================================
class PrecomputedChunkDataset(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        sample_idx: np.ndarray,
        start_idx: np.ndarray,
        segment_length: int,
    ):
        assert len(sample_idx) == len(start_idx)
        self.X = X
        self.Y = Y
        self.sample_idx = sample_idx
        self.start_idx = start_idx
        self.segment_length = segment_length

    def __len__(self):
        return len(self.sample_idx)

    def __getitem__(self, idx):
        sidx = int(self.sample_idx[idx])
        start = int(self.start_idx[idx])
        end = start + self.segment_length

        x = self.X[sidx]
        y = self.Y[sidx]

        if x.shape[-1] < self.segment_length:
            x = ensure_exact_length(x, self.segment_length)
            y = ensure_exact_length(y, self.segment_length)
            start = 0
            end = self.segment_length

        x_chunk = x[:, start:end]
        y_chunk = y[:, start:end]

        if x_chunk.shape[-1] < self.segment_length:
            x_chunk = ensure_exact_length(x_chunk, self.segment_length)
            y_chunk = ensure_exact_length(y_chunk, self.segment_length)

        return torch.from_numpy(x_chunk), torch.from_numpy(y_chunk)


class RandomSubsetDataset(Dataset):
    """
    Randomly sample a subset from a larger precomputed chunk pool
    for each epoch.
    """
    def __init__(self, base_dataset: Dataset, subset_size: int):
        self.base_dataset = base_dataset
        self.subset_size = min(subset_size, len(base_dataset))
        self.indices = None
        self.resample()

    def resample(self):
        self.indices = np.random.choice(
            len(self.base_dataset),
            size=self.subset_size,
            replace=False,
        )

    def __len__(self):
        return self.subset_size

    def __getitem__(self, idx):
        return self.base_dataset[int(self.indices[idx])]


# =========================================================
# Train / validation loop
# =========================================================
def run_epoch(model, loader, optimizer, device, loss_fn, train: bool):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_sisdr = 0.0
    num_batches = 0

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)

        if train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(train):
            pred_wave, _, _ = model(xb)
            loss = loss_fn(pred_wave, yb)
            sisdr_val = -si_sdr_loss(pred_wave, yb).item()

            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

        total_loss += loss.item()
        total_sisdr += sisdr_val
        num_batches += 1

    if num_batches == 0:
        return 0.0, 0.0

    return total_loss / num_batches, total_sisdr / num_batches


# =========================================================
# Main
# =========================================================
def main():
    set_seed(SEED)
    device = get_mps_device()
    print(f"Using device: {device}")

    if not os.path.exists(CHUNK_INDEX_PATH):
        raise FileNotFoundError(
            f"Chunk metadata not found: {CHUNK_INDEX_PATH}\nRun chunk_builder_spec_v3.py first."
        )

    print("Loading waveform dataset...")
    X, Y = load_npy_data(XTRAIN_PATH, YTRAIN_PATH)
    meta = np.load(CHUNK_INDEX_PATH)

    train_base_dataset = PrecomputedChunkDataset(
        X=X,
        Y=Y,
        sample_idx=meta["train_sample_idx"],
        start_idx=meta["train_start_idx"],
        segment_length=TRAIN_SEGMENT_LENGTH,
    )

    val_base_dataset = PrecomputedChunkDataset(
        X=X,
        Y=Y,
        sample_idx=meta["val_sample_idx"],
        start_idx=meta["val_start_idx"],
        segment_length=TRAIN_SEGMENT_LENGTH,
    )

    print(f"Train chunk pool size: {len(train_base_dataset)}")
    print(f"Val chunk pool size:   {len(val_base_dataset)}")
    print(f"Random train samples per epoch: {min(SAMPLES_PER_EPOCH, len(train_base_dataset))}")

    val_loader = DataLoader(
        val_base_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        drop_last=False,
    )

    model = SpectrogramGATAudioSeparation(
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        base_channels=32,
    ).to(device)

    loss_fn = build_loss_fn(
        mr=MRSTFT_WEIGHT,
        si=SISDR_WEIGHT,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    print("\nStarting spectrogram-model training...")
    for epoch in range(1, MAX_EPOCHS + 1):
        train_dataset = RandomSubsetDataset(train_base_dataset, SAMPLES_PER_EPOCH)
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            drop_last=False,
        )

        train_loss, train_sisdr = run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            loss_fn=loss_fn,
            train=True,
        )

        val_loss, val_sisdr = run_epoch(
            model=model,
            loader=val_loader,
            optimizer=optimizer,
            device=device,
            loss_fn=loss_fn,
            train=False,
        )

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss={train_loss:.6f} | "
            f"val_loss={val_loss:.6f} | "
            f"train_SI-SDR={train_sisdr:.4f} dB | "
            f"val_SI-SDR={val_sisdr:.4f} dB"
        )

        improved = val_loss < (best_val_loss - MIN_DELTA)

        if improved:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = copy.deepcopy(model.state_dict())

            torch.save(
                {
                    "model_state_dict": best_state,
                    "best_val_loss": best_val_loss,
                    "mrstft_weight": MRSTFT_WEIGHT,
                    "sisdr_weight": SISDR_WEIGHT,
                    "n_fft": 1024,
                    "hop_length": 256,
                    "win_length": 1024,
                    "samples_per_epoch": min(SAMPLES_PER_EPOCH, len(train_base_dataset)),
                },
                CHECKPOINT_PATH,
            )
            print(f"  Saved best checkpoint: {CHECKPOINT_PATH}")
        else:
            patience_counter += 1
            print(f"  EarlyStopping counter: {patience_counter}/{EARLY_STOPPING_PATIENCE}")

        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print("  Early stopping triggered.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    print("\nTraining complete.")
    print(f"Best validation loss: {best_val_loss:.6f}")


if __name__ == "__main__":
    main()