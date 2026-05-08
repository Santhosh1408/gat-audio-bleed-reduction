import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from model_freqbin_gat import (
    FrequencyBinGATAudioSeparation,
    build_loss_fn,
    si_sdr_loss,
)


# =========================================================
# Config
# =========================================================
XTRAIN_PATH = "/Users/santhoshreddy/ml-graphs-project/data/Xtrain.npy"
YTRAIN_PATH = "/Users/santhoshreddy/ml-graphs-project/data/Ytrain.npy"

CHUNK_INDEX_PATH = "spec_artifacts_v3/spec_chunk_index_v3.npz"

CHECKPOINT_DIR = "checkpoints_freqbin_gat"
BEST_CKPT_PATH = os.path.join(CHECKPOINT_DIR, "best_freqbin_gat.pt")
LATEST_CKPT_PATH = os.path.join(CHECKPOINT_DIR, "latest_freqbin_gat.pt")

SEED = 42

# Signal / STFT
SAMPLE_RATE = 22050
SEGMENT_LENGTH = 22050
N_FFT = 1024
HOP_LENGTH = 256
WIN_LENGTH = 1024

# Model
NUM_CHANNELS = 3
CONNECT_K = 1
HIDDEN_DIM = 128
GAT_HIDDEN = 64
GAT_HEADS = 4
DROPOUT = 0.1

# Optimization
BATCH_SIZE = 4
MAX_EPOCHS = 1000
LR = 1e-3
WEIGHT_DECAY = 1e-5
GRAD_CLIP = 5.0

# Early stopping
PATIENCE = 10
MIN_DELTA = 1e-4

# Loss
MR_WEIGHT = 0.9
SI_WEIGHT = 0.1


# =========================================================
# Utils
# =========================================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# =========================================================
# Dataset
# =========================================================
class ChunkedAudioDataset(Dataset):
    def __init__(self, X, Y, sample_idx, start_idx, segment_length):
        self.X = X
        self.Y = Y
        self.sample_idx = sample_idx
        self.start_idx = start_idx
        self.segment_length = segment_length

    def __len__(self):
        return len(self.sample_idx)

    def __getitem__(self, idx):
        sid = int(self.sample_idx[idx])
        start = int(self.start_idx[idx])
        end = start + self.segment_length

        x_chunk = self.X[sid, :, start:end]
        y_chunk = self.Y[sid, :, start:end]

        x_chunk = torch.tensor(x_chunk, dtype=torch.float32)
        y_chunk = torch.tensor(y_chunk, dtype=torch.float32)

        return x_chunk, y_chunk


# =========================================================
# Load data
# =========================================================
def load_data():
    if not os.path.exists(XTRAIN_PATH):
        raise FileNotFoundError(f"X file not found: {XTRAIN_PATH}")
    if not os.path.exists(YTRAIN_PATH):
        raise FileNotFoundError(f"Y file not found: {YTRAIN_PATH}")
    if not os.path.exists(CHUNK_INDEX_PATH):
        raise FileNotFoundError(f"Chunk index file not found: {CHUNK_INDEX_PATH}")

    print("Loading waveform dataset...")
    X = np.load(XTRAIN_PATH).astype(np.float32)
    Y = np.load(YTRAIN_PATH).astype(np.float32)

    chunk_meta = np.load(CHUNK_INDEX_PATH)
    train_sample_idx = chunk_meta["train_sample_idx"]
    train_start_idx = chunk_meta["train_start_idx"]
    val_sample_idx = chunk_meta["val_sample_idx"]
    val_start_idx = chunk_meta["val_start_idx"]
    segment_length = int(chunk_meta["segment_length"])

    train_ds = ChunkedAudioDataset(X, Y, train_sample_idx, train_start_idx, segment_length)
    val_ds = ChunkedAudioDataset(X, Y, val_sample_idx, val_start_idx, segment_length)

    print(f"Train chunks: {len(train_ds)}")
    print(f"Val chunks:   {len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    return train_loader, val_loader


# =========================================================
# Early stopping
# =========================================================
class EarlyStopping:
    def __init__(self, patience=10, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.counter = 0
        self.should_stop = False

    def step(self, value):
        if value < self.best - self.min_delta:
            self.best = value
            self.counter = 0
            improved = True
        else:
            self.counter += 1
            improved = False
            if self.counter >= self.patience:
                self.should_stop = True
        return improved


# =========================================================
# Train / val epoch
# =========================================================
def run_epoch(model, loader, optimizer, loss_fn, device, train=True):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_sisdr = 0.0
    num_batches = 0

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        if train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(train):
            pred, pred_mag, mag, mask = model(x)
            loss = loss_fn(pred, y)
            sisdr = -si_sdr_loss(pred, y)

            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()

        total_loss += loss.item()
        total_sisdr += sisdr.item()
        num_batches += 1

    avg_loss = total_loss / max(num_batches, 1)
    avg_sisdr = total_sisdr / max(num_batches, 1)

    return avg_loss, avg_sisdr


# =========================================================
# Main
# =========================================================
def main():
    set_seed(SEED)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    device = get_device()
    print(f"Using device: {device}")

    train_loader, val_loader = load_data()

    model = FrequencyBinGATAudioSeparation(
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        segment_length=SEGMENT_LENGTH,
        hidden_dim=HIDDEN_DIM,
        gat_hidden=GAT_HIDDEN,
        gat_heads=GAT_HEADS,
        num_channels=NUM_CHANNELS,
        connect_k=CONNECT_K,
        dropout=DROPOUT,
    ).to(device)

    loss_fn = build_loss_fn(mr=MR_WEIGHT, si=SI_WEIGHT)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
    )

    early_stopper = EarlyStopping(patience=PATIENCE, min_delta=MIN_DELTA)

    best_val_loss = float("inf")

    print("\nStarting frequency-bin GAT training...\n")

    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss, train_sisdr = run_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            train=True,
        )

        val_loss, val_sisdr = run_epoch(
            model=model,
            loader=val_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            train=False,
        )

        scheduler.step(val_loss)

        print(
            f"Epoch {epoch:03d} | "
            f"train_loss: {train_loss:.4f} | "
            f"val_loss: {val_loss:.4f} | "
            f"train_SI-SDR: {train_sisdr:.2f} dB | "
            f"val_SI-SDR: {val_sisdr:.2f} dB"
        )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_sisdr": train_sisdr,
            "val_sisdr": val_sisdr,
            "config": {
                "n_fft": N_FFT,
                "hop_length": HOP_LENGTH,
                "win_length": WIN_LENGTH,
                "segment_length": SEGMENT_LENGTH,
                "hidden_dim": HIDDEN_DIM,
                "gat_hidden": GAT_HIDDEN,
                "gat_heads": GAT_HEADS,
                "num_channels": NUM_CHANNELS,
                "connect_k": CONNECT_K,
                "dropout": DROPOUT,
                "mr_weight": MR_WEIGHT,
                "si_weight": SI_WEIGHT,
            },
        }

        torch.save(checkpoint, LATEST_CKPT_PATH)

        improved = early_stopper.step(val_loss)
        if improved:
            best_val_loss = val_loss
            torch.save(checkpoint, BEST_CKPT_PATH)
            print(f"Saved best checkpoint: {BEST_CKPT_PATH}")
        else:
            print(f"EarlyStopping counter: {early_stopper.counter}/{PATIENCE}")

        if early_stopper.should_stop:
            print(f"\nStopping early at epoch {epoch}.")
            break

    print("\nTraining complete.")
    print(f"Best validation loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()