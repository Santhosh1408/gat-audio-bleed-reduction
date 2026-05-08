import os
import math
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from scipy.io import wavfile

from model_freqbin_gat import (
    FrequencyBinGATAudioSeparation,
    build_loss_fn,
    si_sdr_loss,
)


# =========================================================
# Config
# =========================================================
# IMPORTANT:
# Set XTEST_PATH to your test mixture file.
# You currently shared Ytest_New.npy and Ytrain_New.npy,
# but for model inference we need the mixture input X as well.
XTEST_PATH = "/Users/santhoshreddy/ml-graphs-project/New_Data/Xtest_New.npy"   # <-- update if different
YTEST_PATH = "/Users/santhoshreddy/ml-graphs-project/New_Data/Ytest_New.npy"   # <-- update if different

# Choose which checkpoint to evaluate
CHECKPOINT_PATH = "checkpoints_freqbin_gat_newdata/best_freqbin_gat_newdata.pt"
# Example alternatives:
# CHECKPOINT_PATH = "checkpoints_freqbin_gat_finetune/best_freqbin_gat_finetune.pt"
# CHECKPOINT_PATH = "checkpoints_freqbin_gat/best_freqbin_gat.pt"

OUTPUT_DIR = "test_outputs_freqbin_gat"
NUM_SAMPLES_TO_SAVE = 6      # will test/save only first 6 samples
BATCH_SIZE = 1
SEGMENT_LENGTH = 22050       # 1 second chunks during inference
SAMPLE_RATE = 22050
EPS = 1e-8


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
# Utils
# =========================================================
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def to_float32_audio(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float32, copy=False)


def normalize_for_wav(x: np.ndarray) -> np.ndarray:
    peak = np.max(np.abs(x))
    if peak < EPS:
        return np.zeros_like(x, dtype=np.float32)
    return (x / peak).astype(np.float32)


def save_mono_wav(path: str, audio: np.ndarray, sample_rate: int):
    audio = normalize_for_wav(audio)
    audio_int16 = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(path, sample_rate, audio_int16)


def compute_log_mag_spectrogram(audio: np.ndarray, n_fft=1024, hop_length=256, win_length=1024):
    audio_t = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)
    window = torch.hann_window(win_length)
    spec = torch.stft(
        audio_t,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        center=True,
        return_complex=True,
    )
    mag = torch.abs(spec[0]).cpu().numpy()
    logmag = np.log1p(mag)
    return logmag


def save_log_spectrogram(path: str, audio: np.ndarray, title: str):
    logmag = compute_log_mag_spectrogram(audio)
    plt.figure(figsize=(12, 4))
    plt.imshow(logmag, origin="lower", aspect="auto")
    plt.colorbar(label="log(1 + |STFT|)")
    plt.title(title)
    plt.xlabel("Time frames")
    plt.ylabel("Frequency bins")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


# =========================================================
# Dataset
# =========================================================
class FullAudioTestDataset(Dataset):
    def __init__(self, X, Y, sample_ids):
        self.X = X
        self.Y = Y
        self.sample_ids = sample_ids

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, idx):
        sid = int(self.sample_ids[idx])
        x_full = torch.tensor(self.X[sid], dtype=torch.float32)
        y_full = torch.tensor(self.Y[sid], dtype=torch.float32)
        return x_full, y_full, sid


# =========================================================
# Inference
# =========================================================
def predict_full_audio(model, x_full, segment_length=22050):
    batch_size, num_channels, total_length = x_full.shape
    pred_chunks = []

    for start in range(0, total_length, segment_length):
        end = min(start + segment_length, total_length)
        x_chunk = x_full[:, :, start:end]
        chunk_len = x_chunk.shape[-1]

        if chunk_len < segment_length:
            pad_amount = segment_length - chunk_len
            x_chunk = torch.nn.functional.pad(x_chunk, (0, pad_amount))

        pred_chunk, _, _, _ = model(x_chunk)
        pred_chunk = pred_chunk[:, :, :chunk_len]
        pred_chunks.append(pred_chunk)

    pred_full = torch.cat(pred_chunks, dim=-1)
    return pred_full


# =========================================================
# Main
# =========================================================
def main():
    ensure_dir(OUTPUT_DIR)

    if not os.path.exists(XTEST_PATH):
        raise FileNotFoundError(
            f"X test file not found: {XTEST_PATH}\n"
            "Please set XTEST_PATH to your mixture test file (likely Xtest_New.npy)."
        )
    if not os.path.exists(YTEST_PATH):
        raise FileNotFoundError(f"Y test file not found: {YTEST_PATH}")
    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    device = get_device()
    print(f"Using device: {device}")

    X = np.load(XTEST_PATH).astype(np.float32)
    Y = np.load(YTEST_PATH).astype(np.float32)

    if X.shape != Y.shape:
        raise ValueError(f"X and Y must have same shape. Got X={X.shape}, Y={Y.shape}")
    if X.ndim != 3 or X.shape[1] != 3:
        raise ValueError(f"Expected shape (num_samples, 3, length). Got {X.shape}")

    total_samples = X.shape[0]
    num_eval_samples = min(NUM_SAMPLES_TO_SAVE, total_samples)
    sample_ids = np.arange(num_eval_samples)

    print(f"Loaded X shape: {X.shape}")
    print(f"Loaded Y shape: {Y.shape}")
    print(f"Testing on first {num_eval_samples} samples of full 10-second audio")

    eval_ds = FullAudioTestDataset(X, Y, sample_ids)
    eval_loader = DataLoader(
        eval_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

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
        mr=config.get("mr_weight", 0.9),
        si=config.get("si_weight", 0.1),
    )

    metrics = []

    print("\nRunning evaluation and saving outputs...\n")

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

            sid_int = int(sid.item())
            sample_dir = os.path.join(OUTPUT_DIR, f"sample_{batch_idx+1:02d}_id_{sid_int:04d}")
            ensure_dir(sample_dir)

            x_np = x_full[0].detach().cpu().numpy()
            y_np = y_full[0].detach().cpu().numpy()
            pred_np = pred_full[0].detach().cpu().numpy()

            # Save metrics text
            metrics_txt = os.path.join(sample_dir, "metrics.txt")
            with open(metrics_txt, "w") as f:
                f.write(f"sample_index: {batch_idx + 1}\n")
                f.write(f"dataset_id: {sid_int}\n")
                f.write(f"loss: {loss.item():.6f}\n")
                f.write(f"si_sdr_db: {sisdr.item():.6f}\n")

            # Save audio + spectrograms per channel
            for ch in range(pred_np.shape[0]):
                ch_name = f"source_{ch+1}"

                pred_wav = os.path.join(sample_dir, f"pred_{ch_name}.wav")
                tgt_wav = os.path.join(sample_dir, f"target_{ch_name}.wav")
                mix_wav = os.path.join(sample_dir, f"mixture_{ch_name}.wav")

                save_mono_wav(pred_wav, pred_np[ch], SAMPLE_RATE)
                save_mono_wav(tgt_wav, y_np[ch], SAMPLE_RATE)
                save_mono_wav(mix_wav, x_np[ch], SAMPLE_RATE)

                pred_spec = os.path.join(sample_dir, f"pred_{ch_name}_logspec.png")
                tgt_spec = os.path.join(sample_dir, f"target_{ch_name}_logspec.png")
                mix_spec = os.path.join(sample_dir, f"mixture_{ch_name}_logspec.png")

                save_log_spectrogram(pred_spec, pred_np[ch], f"Predicted {ch_name} | sample {sid_int}")
                save_log_spectrogram(tgt_spec, y_np[ch], f"Target {ch_name} | sample {sid_int}")
                save_log_spectrogram(mix_spec, x_np[ch], f"Mixture {ch_name} | sample {sid_int}")

            metrics.append((sid_int, loss.item(), sisdr.item()))

            print(
                f"Sample {batch_idx + 1:02d} | "
                f"dataset_id: {sid_int} | "
                f"loss: {loss.item():.4f} | "
                f"SI-SDR: {sisdr.item():.2f} dB | "
                f"saved_to: {sample_dir}"
            )

    if len(metrics) > 0:
        avg_loss = sum(m[1] for m in metrics) / len(metrics)
        avg_sisdr = sum(m[2] for m in metrics) / len(metrics)
    else:
        avg_loss = float("nan")
        avg_sisdr = float("nan")

    summary_path = os.path.join(OUTPUT_DIR, "summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"checkpoint: {CHECKPOINT_PATH}\n")
        f.write(f"x_test_path: {XTEST_PATH}\n")
        f.write(f"y_test_path: {YTEST_PATH}\n")
        f.write(f"num_samples_tested: {len(metrics)}\n")
        f.write(f"average_loss: {avg_loss:.6f}\n")
        f.write(f"average_si_sdr_db: {avg_sisdr:.6f}\n\n")
        for sid_int, loss_value, sisdr_value in metrics:
            f.write(
                f"dataset_id={sid_int} | "
                f"loss={loss_value:.6f} | "
                f"si_sdr_db={sisdr_value:.6f}\n"
            )

    print("\n========== Test Summary ==========")
    print(f"Samples tested : {len(metrics)}")
    print(f"Average loss   : {avg_loss:.4f}")
    print(f"Average SI-SDR : {avg_sisdr:.2f} dB")
    print(f"Outputs saved to: {OUTPUT_DIR}")
    print(f"Summary file   : {summary_path}")


if __name__ == "__main__":
    main()
