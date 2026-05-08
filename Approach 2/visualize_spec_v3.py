import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import librosa
import librosa.display

from model_spec_v2 import SpectrogramGATAudioSeparation, get_mps_device

# =========================================================
# Config
# =========================================================
XTRAIN_PATH = "/Users/santhoshreddy/ml-graphs-project/data/Xtrain.npy"
YTRAIN_PATH = "/Users/santhoshreddy/ml-graphs-project/data/Ytrain.npy"

ARTIFACT_DIR = "spec_artifacts_v3"
CHUNK_INDEX_PATH = os.path.join(ARTIFACT_DIR, "spec_chunk_index_v3.npz")
CHECKPOINT_PATH = os.path.join(ARTIFACT_DIR, "best_spec_model_v3.pt")

OUTPUT_DIR = "spectrogram_plots_v3"

TEST_LENGTH = 220500
NUM_SAMPLES_TO_VISUALIZE = 3

SAMPLE_RATE = 22050
N_FFT = 1024
HOP_LENGTH = 256
WIN_LENGTH = 1024


# =========================================================
# Utils
# =========================================================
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


def ensure_exact_length(arr: np.ndarray, target_length: int):
    current_length = arr.shape[-1]
    if current_length > target_length:
        return arr[:, :target_length]
    if current_length < target_length:
        pad_amount = target_length - current_length
        return np.pad(arr, ((0, 0), (0, pad_amount)), mode="constant")
    return arr


def compute_librosa_log_spectrogram(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    win_length: int = WIN_LENGTH,
):
    """
    waveform: (L,)
    returns: log spectrogram in dB
    """
    spec = librosa.stft(
        y=waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window="hann",
        center=True,
    )
    mag = np.abs(spec)
    log_spec_db = librosa.amplitude_to_db(mag, ref=np.max)
    return log_spec_db


def plot_triplet_spectrograms(
    mixed_audio: np.ndarray,
    target_audio: np.ndarray,
    pred_audio: np.ndarray,
    sample_idx: int,
    output_dir: str,
):
    """
    mixed_audio, target_audio, pred_audio: each shape (3, L)
    Creates a 3x3 figure:
        rows = source 1, 2, 3
        cols = mixed, target, predicted
    """
    fig, axes = plt.subplots(3, 3, figsize=(16, 10))
    col_titles = ["Mixed Input", "Target Clean", "Predicted Output"]

    for col in range(3):
        axes[0, col].set_title(col_titles[col], fontsize=12)

    # Precompute all spectrograms first for cleaner scaling
    all_specs = []
    for source_idx in range(3):
        mixed_spec = compute_librosa_log_spectrogram(mixed_audio[source_idx])
        target_spec = compute_librosa_log_spectrogram(target_audio[source_idx])
        pred_spec = compute_librosa_log_spectrogram(pred_audio[source_idx])
        all_specs.append([mixed_spec, target_spec, pred_spec])

    # Shared color range for fair visual comparison
    stacked = np.concatenate([spec.flatten() for row in all_specs for spec in row])
    vmax = np.max(stacked)
    vmin = vmax - 80.0

    for source_idx in range(3):
        for col in range(3):
            ax = axes[source_idx, col]
            spec = all_specs[source_idx][col]

            img = librosa.display.specshow(
                spec,
                sr=SAMPLE_RATE,
                hop_length=HOP_LENGTH,
                x_axis="time",
                y_axis="hz",
                ax=ax,
                cmap="magma",
                vmin=vmin,
                vmax=vmax,
            )

            if col == 0:
                ax.set_ylabel(f"Source {source_idx + 1}\nFrequency (Hz)")
            else:
                ax.set_ylabel("Frequency (Hz)")

            ax.set_xlabel("Time (s)")

            if col == 2:
                cbar = fig.colorbar(img, ax=ax, format="%+2.0f dB", fraction=0.046, pad=0.04)
                cbar.set_label("Log Magnitude (dB)")

    fig.suptitle(f"Librosa Log Spectrogram Comparison - Test Sample {sample_idx}", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"sample_{sample_idx}_librosa_log_spectrogram.png")
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved spectrogram figure to: {save_path}")


# =========================================================
# Main
# =========================================================
def main():
    device = get_mps_device()
    print(f"Using device: {device}")

    if not os.path.exists(CHUNK_INDEX_PATH):
        raise FileNotFoundError(
            f"Chunk metadata not found: {CHUNK_INDEX_PATH}\nRun chunk_builder_spec_v3.py first."
        )

    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}\nRun train_spec_v3.py first."
        )

    X, Y = load_npy_data(XTRAIN_PATH, YTRAIN_PATH)
    meta = np.load(CHUNK_INDEX_PATH)

    test_idx = meta["test_idx"]
    X_test = X[test_idx]
    Y_test = Y[test_idx]

    model = SpectrogramGATAudioSeparation(
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        base_channels=32,
    ).to(device)

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    num_samples = min(NUM_SAMPLES_TO_VISUALIZE, len(X_test))
    print(f"Visualizing {num_samples} test samples...")

    with torch.no_grad():
        for i in range(num_samples):
            x = ensure_exact_length(X_test[i], TEST_LENGTH)
            y = ensure_exact_length(Y_test[i], TEST_LENGTH)

            x_tensor = torch.from_numpy(x).unsqueeze(0).to(device)
            pred_wave, _, _ = model(x_tensor)

            pred_np = pred_wave.squeeze(0).cpu().numpy()

            plot_triplet_spectrograms(
                mixed_audio=x,
                target_audio=y,
                pred_audio=pred_np,
                sample_idx=i + 1,
                output_dir=OUTPUT_DIR,
            )

    print("Done.")


if __name__ == "__main__":
    main()