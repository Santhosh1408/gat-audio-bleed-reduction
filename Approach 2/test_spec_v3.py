import os
import wave

import numpy as np
import torch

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

OUTPUT_DIR = "Test_audios_spec_v3"

SAMPLE_RATE = 22050
TEST_LENGTH = 220500
NUM_SAVE_AUDIO_SAMPLES = 5

MRSTFT_WEIGHT = 0.95
SISDR_WEIGHT = 0.05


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


def save_wav_mono(path: str, audio: np.ndarray, sample_rate: int):
    audio = np.asarray(audio, dtype=np.float32)

    max_abs = np.max(np.abs(audio))
    if max_abs > 1.0:
        audio = audio / (max_abs + 1e-8)

    audio_int16 = (audio * 32767.0).clip(-32768, 32767).astype(np.int16)

    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_int16.tobytes())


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
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        base_channels=32,
    ).to(device)

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    loss_fn = build_loss_fn(
        mr=MRSTFT_WEIGHT,
        si=SISDR_WEIGHT,
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_combined = []
    all_sisdr = []

    print("\nTesting spectrogram model on full 10-second samples...")
    with torch.no_grad():
        for i in range(len(X_test)):
            x = ensure_exact_length(X_test[i], TEST_LENGTH)
            y = ensure_exact_length(Y_test[i], TEST_LENGTH)

            x_tensor = torch.from_numpy(x).unsqueeze(0).to(device)
            y_tensor = torch.from_numpy(y).unsqueeze(0).to(device)

            pred_wave, _, _ = model(x_tensor)

            combined = loss_fn(pred_wave, y_tensor).item()
            sisdr = -si_sdr_loss(pred_wave, y_tensor).item()

            all_combined.append(combined)
            all_sisdr.append(sisdr)

            print(
                f"Sample {i+1:02d}/{len(X_test)} | "
                f"CombinedLoss={combined:.6f} | "
                f"SI-SDR={sisdr:.4f} dB"
            )

            if i < NUM_SAVE_AUDIO_SAMPLES:
                sample_dir = os.path.join(OUTPUT_DIR, f"file_{i+1}")
                os.makedirs(sample_dir, exist_ok=True)

                pred_np = pred_wave.squeeze(0).cpu().numpy()

                for s in range(3):
                    save_wav_mono(
                        os.path.join(sample_dir, f"mixed_source_{s+1}.wav"),
                        x[s],
                        SAMPLE_RATE,
                    )

                for s in range(3):
                    save_wav_mono(
                        os.path.join(sample_dir, f"target_clean_source_{s+1}.wav"),
                        y[s],
                        SAMPLE_RATE,
                    )

                for s in range(3):
                    save_wav_mono(
                        os.path.join(sample_dir, f"predicted_source_{s+1}.wav"),
                        pred_np[s],
                        SAMPLE_RATE,
                    )

    print("\nTesting complete.")
    print(f"Average Combined Loss: {float(np.mean(all_combined)):.6f}")
    print(f"Average SI-SDR: {float(np.mean(all_sisdr)):.4f} dB")
    print(f"Saved first {min(NUM_SAVE_AUDIO_SAMPLES, len(X_test))} outputs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()