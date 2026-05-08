import os
import random
from typing import List, Tuple

import numpy as np


# =========================================================
# Config
# =========================================================
XTRAIN_PATH = "/Users/santhoshreddy/ml-graphs-project/data/Xtrain.npy"
YTRAIN_PATH = "/Users/santhoshreddy/ml-graphs-project/data/Ytrain.npy"

ARTIFACT_DIR = "spec_artifacts_v3"
CHUNK_INDEX_PATH = os.path.join(ARTIFACT_DIR, "spec_chunk_index_v3.npz")

SEGMENT_LENGTH = 22050          # 1 second at 22050 Hz
STRIDE = 11025                 # 50% overlap while scanning
MAX_CHUNKS_PER_AUDIO = 3       # keep up to 3 valid chunks per audio
ENERGY_THRESHOLD = 1e-4        # all 3 clean sources must be active above this

TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10
SEED = 42


# =========================================================
# Utils
# =========================================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def load_npy_data(x_path: str, y_path: str):
    if not os.path.exists(x_path):
        raise FileNotFoundError(f"Xtrain file not found: {x_path}")
    if not os.path.exists(y_path):
        raise FileNotFoundError(f"Ytrain file not found: {y_path}")

    X = np.load(x_path).astype(np.float32)
    Y = np.load(y_path).astype(np.float32)

    if X.shape != Y.shape:
        raise ValueError(f"X and Y must have same shape. Got X={X.shape}, Y={Y.shape}")
    if X.ndim != 3 or X.shape[1] != 3:
        raise ValueError(f"Expected X/Y shape like (num_samples, 3, length). Got {X.shape}")

    return X, Y


def source_is_active(clean_chunk: np.ndarray, energy_threshold: float) -> bool:
    """
    clean_chunk shape: (3, segment_length)
    We check the clean target Y, because the requirement is that all 3 true sources are present.
    """
    per_source_energy = np.mean(np.abs(clean_chunk), axis=1)
    return np.all(per_source_energy > energy_threshold)


def collect_valid_starts(y_sample: np.ndarray) -> List[int]:
    total_length = y_sample.shape[-1]
    valid_starts = []

    if total_length < SEGMENT_LENGTH:
        return valid_starts

    last_start = total_length - SEGMENT_LENGTH
    for start in range(0, last_start + 1, STRIDE):
        end = start + SEGMENT_LENGTH
        clean_chunk = y_sample[:, start:end]
        if source_is_active(clean_chunk, ENERGY_THRESHOLD):
            valid_starts.append(start)

    return valid_starts


def choose_chunk_starts(valid_starts: List[int], max_chunks: int) -> np.ndarray:
    if len(valid_starts) == 0:
        return np.array([], dtype=np.int64)
    if len(valid_starts) <= max_chunks:
        return np.array(sorted(valid_starts), dtype=np.int64)

    chosen = np.random.choice(valid_starts, size=max_chunks, replace=False)
    return np.array(sorted(chosen.tolist()), dtype=np.int64)


def split_sample_indices(num_samples: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.arange(num_samples)
    np.random.shuffle(indices)

    n_train = int(TRAIN_RATIO * num_samples)
    n_val = int(VAL_RATIO * num_samples)
    n_test = num_samples - n_train - n_val

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:n_train + n_val + n_test]
    return np.sort(train_idx), np.sort(val_idx), np.sort(test_idx)


def build_chunk_pool(Y: np.ndarray, sample_indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    all_sample_idx = []
    all_start_idx = []

    for sample_id in sample_indices:
        valid_starts = collect_valid_starts(Y[sample_id])
        chosen_starts = choose_chunk_starts(valid_starts, MAX_CHUNKS_PER_AUDIO)

        for start in chosen_starts:
            all_sample_idx.append(int(sample_id))
            all_start_idx.append(int(start))

    return np.array(all_sample_idx, dtype=np.int64), np.array(all_start_idx, dtype=np.int64)


# =========================================================
# Main
# =========================================================
def main():
    set_seed(SEED)
    os.makedirs(ARTIFACT_DIR, exist_ok=True)

    print("Loading dataset...")
    X, Y = load_npy_data(XTRAIN_PATH, YTRAIN_PATH)
    num_samples = X.shape[0]

    print(f"Total full audio files: {num_samples}")
    train_idx, val_idx, test_idx = split_sample_indices(num_samples)
    print(f"Train full files: {len(train_idx)}")
    print(f"Val full files:   {len(val_idx)}")
    print(f"Test full files:  {len(test_idx)}")

    print("\nBuilding train chunk pool...")
    train_sample_idx, train_start_idx = build_chunk_pool(Y, train_idx)
    print(f"Train chunk pool size: {len(train_sample_idx)}")

    print("\nBuilding val chunk pool...")
    val_sample_idx, val_start_idx = build_chunk_pool(Y, val_idx)
    print(f"Val chunk pool size:   {len(val_sample_idx)}")

    if len(train_sample_idx) == 0:
        raise RuntimeError("No valid training chunks found. Try lowering ENERGY_THRESHOLD.")
    if len(val_sample_idx) == 0:
        raise RuntimeError("No valid validation chunks found. Try lowering ENERGY_THRESHOLD.")

    np.savez(
        CHUNK_INDEX_PATH,
        train_sample_idx=train_sample_idx,
        train_start_idx=train_start_idx,
        val_sample_idx=val_sample_idx,
        val_start_idx=val_start_idx,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        segment_length=SEGMENT_LENGTH,
        stride=STRIDE,
        max_chunks_per_audio=MAX_CHUNKS_PER_AUDIO,
        energy_threshold=ENERGY_THRESHOLD,
        seed=SEED,
    )

    print(f"\nSaved chunk metadata to: {CHUNK_INDEX_PATH}")


if __name__ == "__main__":
    main()
