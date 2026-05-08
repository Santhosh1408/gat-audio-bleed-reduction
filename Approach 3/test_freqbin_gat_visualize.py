import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from scipy.io.wavfile import write as wav_write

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

OUTPUT_DIR = "freqbin_gat_test_outputs"
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
AUDIO_DIR = os.path.join(OUTPUT_DIR, "audio")

NUM_SAMPLES_TO_VISUALIZE = 5
SAMPLE_RATE = 22050
BATCH_SIZE = 1
SEGMENT_LENGTH = 22050   # 1-second chunks during inference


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
# Data loading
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

    print(f"Full 10-second test samples available: {len(eval_ds)}")
    return eval_loader


# =========================================================
# Full-audio chunked inference
# =========================================================
def predict_full_audio(model, x_full, segment_length=22050):
    """
    x_full: (B, 3, L)
    returns:
        pred_full: (B, 3, L)
    """
    batch_size, num_channels, total_length = x_full.shape
    pred_chunks = []

    for start in range(0, total_length, segment_length):
        end = min(start + segment_length, total_length)

        x_chunk = x_full[:, :, start:end]
        chunk_len = x_chunk.shape[-1]

        if chunk_len < segment_length:
            pad_amount = segment_length - chunk_len
            x_chunk = torch.nn.functional.pad(x_chunk, (0, pad_amount))

        pred_chunk, pred_mag, mag, mask = model(x_chunk)

        pred_chunk = pred_chunk[:, :, :chunk_len]
        pred_chunks.append(pred_chunk)

    pred_full = torch.cat(pred_chunks, dim=-1)
    return pred_full


# =========================================================
# Audio helpers
# =========================================================
def normalize_audio_for_wav(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    peak = np.max(np.abs(x))
    if peak < 1e-8:
        return x
    return x / peak


def save_audio_triplet(sample_idx, x, pred, y, sr=SAMPLE_RATE):
    os.makedirs(AUDIO_DIR, exist_ok=True)

    for ch in range(3):
        x_ch = normalize_audio_for_wav(x[ch])
        pred_ch = normalize_audio_for_wav(pred[ch])
        y_ch = normalize_audio_for_wav(y[ch])

        wav_write(
            os.path.join(AUDIO_DIR, f"sample_{sample_idx:02d}_input_ch{ch}.wav"),
            sr,
            (x_ch * 32767).astype(np.int16),
        )
        wav_write(
            os.path.join(AUDIO_DIR, f"sample_{sample_idx:02d}_pred_ch{ch}.wav"),
            sr,
            (pred_ch * 32767).astype(np.int16),
        )
        wav_write(
            os.path.join(AUDIO_DIR, f"sample_{sample_idx:02d}_target_ch{ch}.wav"),
            sr,
            (y_ch * 32767).astype(np.int16),
        )


# =========================================================
# Plot helpers
# =========================================================
def compute_log_spectrogram(signal, n_fft=1024, hop_length=256, win_length=1024):
    if isinstance(signal, np.ndarray):
        signal = torch.tensor(signal, dtype=torch.float32)

    window = torch.hann_window(win_length)
    spec = torch.stft(
        signal,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        return_complex=True,
    )
    mag = torch.abs(spec)
    logmag = torch.log1p(mag)
    return logmag.cpu().numpy()


def save_waveform_plot(sample_idx, x, pred, y):
    os.makedirs(PLOTS_DIR, exist_ok=True)

    fig, axes = plt.subplots(3, 3, figsize=(18, 10))
    col_titles = ["Input", "Prediction", "Target"]

    for c in range(3):
        signals = [x[c], pred[c], y[c]]
        for j in range(3):
            axes[c, j].plot(signals[j], linewidth=0.6)
            axes[c, j].set_title(f"{col_titles[j]} - Ch {c}")
            axes[c, j].set_xlabel("Samples")
            axes[c, j].set_ylabel("Amplitude")

    fig.suptitle(f"10-second Waveform Comparison - Sample {sample_idx}", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    save_path = os.path.join(PLOTS_DIR, f"sample_{sample_idx:02d}_waveforms.png")
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def save_spectrogram_plot(sample_idx, x, pred, y):
    os.makedirs(PLOTS_DIR, exist_ok=True)

    fig, axes = plt.subplots(3, 3, figsize=(18, 10))
    col_titles = ["Input", "Prediction", "Target"]

    for c in range(3):
        specs = [
            compute_log_spectrogram(x[c]),
            compute_log_spectrogram(pred[c]),
            compute_log_spectrogram(y[c]),
        ]

        for j in range(3):
            im = axes[c, j].imshow(
                specs[j],
                origin="lower",
                aspect="auto",
            )
            axes[c, j].set_title(f"{col_titles[j]} - Ch {c}")
            axes[c, j].set_xlabel("Time Frames")
            axes[c, j].set_ylabel("Frequency Bins")
            fig.colorbar(im, ax=axes[c, j], fraction=0.046, pad=0.04)

    fig.suptitle(f"10-second Spectrogram Comparison - Sample {sample_idx}", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    save_path = os.path.join(PLOTS_DIR, f"sample_{sample_idx:02d}_spectrograms.png")
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


# =========================================================
# Main
# =========================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    os.makedirs(AUDIO_DIR, exist_ok=True)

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

    print("\nGenerating 10-second waveform plots, spectrogram plots, and wav files...\n")

    saved = 0
    total_loss = 0.0
    total_sisdr = 0.0
    total_count = 0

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
            total_count += 1

            x_np = x_full[0].cpu().numpy()
            pred_np = pred_full[0].cpu().numpy()
            y_np = y_full[0].cpu().numpy()

            if saved < NUM_SAMPLES_TO_VISUALIZE:
                sample_name = saved + 1

                save_waveform_plot(sample_name, x_np, pred_np, y_np)
                save_spectrogram_plot(sample_name, x_np, pred_np, y_np)
                save_audio_triplet(sample_name, x_np, pred_np, y_np, sr=SAMPLE_RATE)

                print(
                    f"Saved sample {sample_name} | "
                    f"dataset_id={int(sid.item())} | "
                    f"loss={loss.item():.4f} | "
                    f"SI-SDR={sisdr.item():.2f} dB"
                )
                saved += 1

            if saved >= NUM_SAMPLES_TO_VISUALIZE:
                break

    avg_loss = total_loss / max(total_count, 1)
    avg_sisdr = total_sisdr / max(total_count, 1)

    print("\n========== 10-second Visualization Done ==========")
    print(f"Saved waveform plots to : {PLOTS_DIR}")
    print(f"Saved spectrogram plots to : {PLOTS_DIR}")
    print(f"Saved wav files to : {AUDIO_DIR}")
    print(f"Average loss over processed samples   : {avg_loss:.4f}")
    print(f"Average SI-SDR over processed samples : {avg_sisdr:.2f} dB")


if __name__ == "__main__":
    main()