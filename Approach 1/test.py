import os
import wave
import numpy as np
import torch

from model import GATAudioSeparation, si_sdr_loss, combined_loss


# =========================================================
# Force MPS (Apple GPU)
# =========================================================
torch.set_float32_matmul_precision("high")

if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using device: MPS (Apple GPU)")
else:
    raise RuntimeError("MPS not available. Please check PyTorch installation.")


# =========================================================
# Config
# =========================================================
XTRAIN_PATH = "/Users/santhoshreddy/ml-graphs-project/data/Xtrain.npy"
YTRAIN_PATH = "/Users/santhoshreddy/ml-graphs-project/data/Ytrain.npy"

CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "gat_sisdr.pt")
SPLIT_PATH = os.path.join(CHECKPOINT_DIR, "data_split.npz")

OUTPUT_DIR = "Test audios"

SAMPLE_RATE = 22050
TEST_LENGTH = 220500
NUM_SAVE_AUDIO_SAMPLES = 5


# =========================================================
# Utils
# =========================================================
def load_npy_data(x_path, y_path):
    X = np.load(x_path).astype(np.float32)
    Y = np.load(y_path).astype(np.float32)

    if X.shape != Y.shape:
        raise ValueError("X and Y shapes do not match")

    return X, Y


def ensure_exact_length(arr, target_length):
    current_length = arr.shape[-1]

    if current_length > target_length:
        return arr[:, :target_length]

    if current_length < target_length:
        pad = target_length - current_length
        return np.pad(arr, ((0, 0), (0, pad)), mode="constant")

    return arr


def save_wav_mono(path, audio, sample_rate):
    audio = np.asarray(audio, dtype=np.float32)

    max_val = np.max(np.abs(audio))
    if max_val > 1.0:
        audio = audio / (max_val + 1e-8)

    audio_int16 = (audio * 32767).astype(np.int16)

    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio_int16.tobytes())


# =========================================================
# Main Testing
# =========================================================
def main():
    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError("Model checkpoint not found")

    if not os.path.exists(SPLIT_PATH):
        raise FileNotFoundError("Split file not found. Run train.py first")

    print("\nLoading data...")
    X, Y = load_npy_data(XTRAIN_PATH, YTRAIN_PATH)

    split = np.load(SPLIT_PATH)
    test_idx = split["test_idx"]

    X_test = X[test_idx]
    Y_test = Y[test_idx]

    print(f"Testing on {len(X_test)} samples")

    # Load model
    model = GATAudioSeparation().to(device)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_sisdr = []
    all_combined = []

    print("\n" + "=" * 60)
    print("Testing SI-SDR Model")
    print("=" * 60)

    with torch.no_grad():
        for i in range(len(X_test)):
            x = ensure_exact_length(X_test[i], TEST_LENGTH)
            y = ensure_exact_length(Y_test[i], TEST_LENGTH)

            x_tensor = torch.from_numpy(x).unsqueeze(0).to(device)
            y_tensor = torch.from_numpy(y).unsqueeze(0).to(device)

            pred = model(x_tensor)

            sisdr = -si_sdr_loss(pred, y_tensor).item()
            comb = combined_loss(pred, y_tensor).item()

            all_sisdr.append(sisdr)
            all_combined.append(comb)

            print(f"Sample {i+1} | SI-SDR: {sisdr:.4f} dB | Loss: {comb:.6f}")

            # Save first 5 samples
            if i < NUM_SAVE_AUDIO_SAMPLES:
                folder = os.path.join(OUTPUT_DIR, f"file_{i+1}")
                os.makedirs(folder, exist_ok=True)

                pred_np = pred.squeeze(0).cpu().numpy()

                for s in range(3):
                    save_wav_mono(f"{folder}/mixed_{s+1}.wav", x[s], SAMPLE_RATE)
                    save_wav_mono(f"{folder}/target_{s+1}.wav", y[s], SAMPLE_RATE)
                    save_wav_mono(f"{folder}/pred_{s+1}.wav", pred_np[s], SAMPLE_RATE)

    print("\n====================================")
    print(f"Avg SI-SDR: {np.mean(all_sisdr):.4f} dB")
    print(f"Avg Loss: {np.mean(all_combined):.6f}")
    print("Audio saved in 'Test audios/'")
    print("====================================")


if __name__ == "__main__":
    main()