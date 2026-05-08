import os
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
CHECKPOINT_PATH = "checkpoints_freqbin_gat/best_freqbin_gat.pt"

BATCH_SIZE = 1
SEGMENT_LENGTH = 22050   # 1 second chunks during inference
SAMPLE_RATE = 22050


# =========================================================
# Device
# =========================================================
def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# =========================================================
# Dataset
# =========================================================
class FullAudioTestDataset(Dataset):
    """
    Full 10-second test samples
    """
    def __init__(self, X, Y, test_idx):
        self.X = X
        self.Y = Y
        self.test_idx = test_idx

    def __len__(self):
        return len(self.test_idx)

    def __getitem__(self, idx):
        sid = int(self.test_idx[idx])

        x_full = self.X[sid]   # (3, full_length)
        y_full = self.Y[sid]   # (3, full_length)

        x_full = torch.tensor(x_full, dtype=torch.float32)
        y_full = torch.tensor(y_full, dtype=torch.float32)

        return x_full, y_full, sid


# =========================================================
# Load eval data
# =========================================================
def load_eval_loader():
    if not os.path.exists(XTRAIN_PATH):
        raise FileNotFoundError(f"X file not found: {XTRAIN_PATH}")
    if not os.path.exists(YTRAIN_PATH):
        raise FileNotFoundError(f"Y file not found: {YTRAIN_PATH}")
    if not os.path.exists(CHUNK_INDEX_PATH):
        raise FileNotFoundError(f"Chunk index file not found: {CHUNK_INDEX_PATH}")

    X = np.load(XTRAIN_PATH).astype(np.float32)
    Y = np.load(YTRAIN_PATH).astype(np.float32)
    chunk_meta = np.load(CHUNK_INDEX_PATH)

    test_idx = chunk_meta["test_idx"]

    eval_ds = FullAudioTestDataset(X, Y, test_idx)
    eval_loader = DataLoader(
        eval_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    print(f"Full 10-second test samples: {len(eval_ds)}")
    return eval_loader


# =========================================================
# Chunked inference for full 10-second audio
# =========================================================
def predict_full_audio(model, x_full, segment_length=22050):
    """
    x_full: (B, 3, L)
    returns:
        pred_full: (B, 3, L)

    The 10-second sample is split into 1-second chunks,
    each chunk is passed through the model,
    and outputs are concatenated back.
    """
    batch_size, num_channels, total_length = x_full.shape
    pred_chunks = []

    for start in range(0, total_length, segment_length):
        end = min(start + segment_length, total_length)

        x_chunk = x_full[:, :, start:end]
        chunk_len = x_chunk.shape[-1]

        # Pad last chunk if needed
        if chunk_len < segment_length:
            pad_amount = segment_length - chunk_len
            x_chunk = torch.nn.functional.pad(x_chunk, (0, pad_amount))

        pred_chunk, pred_mag, mag, mask = model(x_chunk)

        # Remove padding
        pred_chunk = pred_chunk[:, :, :chunk_len]
        pred_chunks.append(pred_chunk)

    pred_full = torch.cat(pred_chunks, dim=-1)
    return pred_full


# =========================================================
# Main
# =========================================================
def main():
    device = get_device()
    print(f"Using device: {device}")

    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    config = checkpoint["config"]

    model = FrequencyBinGATAudioSeparation(
        n_fft=config["n_fft"],
        hop_length=config["hop_length"],
        win_length=config["win_length"],
        segment_length=config["segment_length"],
        hidden_dim=config["hidden_dim"],
        gat_hidden=config["gat_hidden"],
        gat_heads=config["gat_heads"],
        num_channels=config["num_channels"],
        connect_k=config["connect_k"],
        dropout=config["dropout"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    loss_fn = build_loss_fn(
        mr=config["mr_weight"],
        si=config["si_weight"],
    )

    eval_loader = load_eval_loader()

    total_loss = 0.0
    total_sisdr = 0.0
    num_samples = 0

    print("\nRunning full 10-second evaluation...\n")

    with torch.no_grad():
        for batch_idx, (x_full, y_full, sid) in enumerate(eval_loader):
            x_full = x_full.to(device)
            y_full = y_full.to(device)

            pred_full = predict_full_audio(
                model=model,
                x_full=x_full,
                segment_length=SEGMENT_LENGTH,
            )

            loss = loss_fn(pred_full, y_full)
            sisdr = -si_sdr_loss(pred_full, y_full)

            total_loss += loss.item()
            total_sisdr += sisdr.item()
            num_samples += 1

            print(
                f"Sample {batch_idx + 1:03d} | "
                f"dataset_id: {int(sid.item())} | "
                f"loss: {loss.item():.4f} | "
                f"SI-SDR: {sisdr.item():.2f} dB"
            )

    avg_loss = total_loss / max(num_samples, 1)
    avg_sisdr = total_sisdr / max(num_samples, 1)

    print("\n========== Final 10-second Evaluation ==========")
    print(f"Average loss   : {avg_loss:.4f}")
    print(f"Average SI-SDR : {avg_sisdr:.2f} dB")


if __name__ == "__main__":
    main()