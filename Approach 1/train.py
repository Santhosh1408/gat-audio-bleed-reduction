import os
import copy
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from model import GATAudioSeparation, si_sdr_loss, combined_loss


# =========================================================
# Config
# =========================================================
XTRAIN_PATH = "/Users/santhoshreddy/ml-graphs-project/data/Xtrain.npy"
YTRAIN_PATH = "/Users/santhoshreddy/ml-graphs-project/data/Ytrain.npy"

CHECKPOINT_DIR = "checkpoints"
SPLIT_PATH = os.path.join(CHECKPOINT_DIR, "data_split.npz")

SAMPLE_RATE = 22050
TRAIN_SEGMENT_LENGTH = 22050   # 1 second
TEST_LENGTH = 220500           # 10 seconds

NUM_TEST_SAMPLES = 10
VAL_RATIO = 0.10

BATCH_SIZE = 8
LR = 3e-4
MAX_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 10
MIN_DELTA = 1e-4

SEED = 42
NUM_WORKERS = 0

ENERGY_THRESHOLD_RATIO = 0.05
MAX_WINDOW_SEARCH = 128

LOSS_CONFIGS = [
    {"name": "sisdr", "loss_fn": si_sdr_loss},
    {"name": "combined", "loss_fn": combined_loss},
]


# =========================================================
# Utils
# =========================================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_npy_data(x_path: str, y_path: str):
    if not os.path.exists(x_path):
        raise FileNotFoundError(f"Xtrain file not found: {x_path}")
    if not os.path.exists(y_path):
        raise FileNotFoundError(f"Ytrain file not found: {y_path}")

    X = np.load(x_path).astype(np.float32)
    Y = np.load(y_path).astype(np.float32)

    if X.ndim != 3 or Y.ndim != 3:
        raise ValueError(f"Expected X and Y shape (N, 3, L). Got X={X.shape}, Y={Y.shape}")

    if X.shape != Y.shape:
        raise ValueError(f"X and Y must have same shape. Got X={X.shape}, Y={Y.shape}")

    if X.shape[1] != 3:
        raise ValueError(f"Expected 3 sources/nodes. Got shape {X.shape}")

    return X, Y


def make_split_indices(num_total: int, num_test: int, val_ratio: float, seed: int):
    if num_total <= num_test:
        raise ValueError(f"Need more than {num_test} samples. Got {num_total}")

    rng = np.random.default_rng(seed)
    indices = np.arange(num_total)
    rng.shuffle(indices)

    test_idx = indices[:num_test]
    remaining = indices[num_test:]

    num_val = max(1, int(round(len(remaining) * val_ratio)))
    val_idx = remaining[:num_val]
    train_idx = remaining[num_val:]

    if len(train_idx) == 0:
        raise ValueError("No training samples left after split.")

    return train_idx, val_idx, test_idx


def save_split(train_idx, val_idx, test_idx, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, train_idx=train_idx, val_idx=val_idx, test_idx=test_idx)


def compute_window_energy(signal_1d: np.ndarray, segment_length: int) -> np.ndarray:
    """
    Fast sliding-window energy using convolution.
    signal_1d shape: (L,)
    returns: (num_windows,)
    """
    squared = signal_1d.astype(np.float64) ** 2
    kernel = np.ones(segment_length, dtype=np.float64)
    energy = np.convolve(squared, kernel, mode="valid")
    return energy.astype(np.float32)


def select_active_chunk_start(
    clean_sources: np.ndarray,
    segment_length: int,
    energy_threshold_ratio: float = 0.05,
) -> int:
    """
    clean_sources: (3, L)
    Returns a start index for a 1-second chunk where all 3 sources are active.
    Falls back to the best available chunk if strict condition is not met.
    """
    _, total_length = clean_sources.shape

    if total_length <= segment_length:
        return 0

    per_source_energies = []
    thresholds = []

    for s in range(clean_sources.shape[0]):
        e = compute_window_energy(clean_sources[s], segment_length)  # (num_windows,)
        per_source_energies.append(e)
        thresholds.append(max(float(e.max()) * energy_threshold_ratio, 1e-8))

    valid_mask = np.ones_like(per_source_energies[0], dtype=bool)
    for e, thr in zip(per_source_energies, thresholds):
        valid_mask &= (e >= thr)

    valid_starts = np.where(valid_mask)[0]
    if len(valid_starts) > 0:
        return int(np.random.choice(valid_starts))

    stacked = np.stack(per_source_energies, axis=0)  # (3, num_windows)
    min_energy_across_sources = stacked.min(axis=0)
    best_start = int(np.argmax(min_energy_across_sources))
    return best_start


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
class TrainAudioDataset(Dataset):
    """
    Uses 1-second chunks.
    Tries to choose a chunk where all 3 clean sources are present.
    """

    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        segment_length: int = 22050,
        energy_threshold_ratio: float = 0.05,
    ):
        self.X = X
        self.Y = Y
        self.segment_length = segment_length
        self.energy_threshold_ratio = energy_threshold_ratio

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]  # (3, L)
        y = self.Y[idx]  # (3, L)

        total_length = x.shape[-1]
        if total_length < self.segment_length:
            x = ensure_exact_length(x, self.segment_length)
            y = ensure_exact_length(y, self.segment_length)
            start = 0
        else:
            start = select_active_chunk_start(
                clean_sources=y,
                segment_length=self.segment_length,
                energy_threshold_ratio=self.energy_threshold_ratio,
            )

        end = start + self.segment_length
        x_seg = x[:, start:end]
        y_seg = y[:, start:end]

        return torch.from_numpy(x_seg), torch.from_numpy(y_seg)


class ValAudioDataset(Dataset):
    """
    Validation also uses 1-second chunks, but deterministically:
    picks the best chunk where all 3 sources are active.
    """

    def __init__(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        segment_length: int = 22050,
        energy_threshold_ratio: float = 0.05,
    ):
        self.X = X
        self.Y = Y
        self.segment_length = segment_length
        self.energy_threshold_ratio = energy_threshold_ratio

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.Y[idx]

        total_length = x.shape[-1]
        if total_length < self.segment_length:
            x = ensure_exact_length(x, self.segment_length)
            y = ensure_exact_length(y, self.segment_length)
            start = 0
        else:
            # deterministic choice for validation
            start = select_active_chunk_start(
                clean_sources=y,
                segment_length=self.segment_length,
                energy_threshold_ratio=self.energy_threshold_ratio,
            )

        end = start + self.segment_length
        x_seg = x[:, start:end]
        y_seg = y[:, start:end]

        return torch.from_numpy(x_seg), torch.from_numpy(y_seg)


# =========================================================
# Training / Validation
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
            pred = model(xb)
            loss = loss_fn(pred, yb)
            sisdr_value = -si_sdr_loss(pred, yb).item()

            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

        total_loss += loss.item()
        total_sisdr += sisdr_value
        num_batches += 1

    if num_batches == 0:
        return 0.0, 0.0

    return total_loss / num_batches, total_sisdr / num_batches


def train_one_model(
    model_name: str,
    loss_fn,
    train_loader,
    val_loader,
    device,
):
    print("\n" + "=" * 70)
    print(f"Training model: {model_name}")
    print("=" * 70)

    model = GATAudioSeparation(
        num_nodes=3,
        base_channels=64,
        gat_heads=4,
        gat_dim=64,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    checkpoint_path = os.path.join(CHECKPOINT_DIR, f"gat_{model_name}.pt")

    for epoch in range(1, MAX_EPOCHS + 1):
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
                    "model_name": model_name,
                    "model_state_dict": best_state,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_loss": best_val_loss,
                    "sample_rate": SAMPLE_RATE,
                    "train_segment_length": TRAIN_SEGMENT_LENGTH,
                    "test_length": TEST_LENGTH,
                },
                checkpoint_path,
            )
            print(f"  Saved best checkpoint: {checkpoint_path}")
        else:
            patience_counter += 1
            print(f"  EarlyStopping counter: {patience_counter}/{EARLY_STOPPING_PATIENCE}")

        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"  Early stopping triggered for {model_name}.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, best_val_loss


# =========================================================
# Main
# =========================================================
def main():
    set_seed(SEED)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    X, Y = load_npy_data(XTRAIN_PATH, YTRAIN_PATH)
    print(f"Loaded X shape: {X.shape}")
    print(f"Loaded Y shape: {Y.shape}")

    train_idx, val_idx, test_idx = make_split_indices(
        num_total=len(X),
        num_test=NUM_TEST_SAMPLES,
        val_ratio=VAL_RATIO,
        seed=SEED,
    )
    save_split(train_idx, val_idx, test_idx, SPLIT_PATH)

    print(f"Train samples: {len(train_idx)}")
    print(f"Val samples:   {len(val_idx)}")
    print(f"Test samples:  {len(test_idx)}")
    print(f"Split saved to: {SPLIT_PATH}")

    X_train, Y_train = X[train_idx], Y[train_idx]
    X_val, Y_val = X[val_idx], Y[val_idx]

    train_dataset = TrainAudioDataset(
        X_train,
        Y_train,
        segment_length=TRAIN_SEGMENT_LENGTH,
        energy_threshold_ratio=ENERGY_THRESHOLD_RATIO,
    )
    val_dataset = ValAudioDataset(
        X_val,
        Y_val,
        segment_length=TRAIN_SEGMENT_LENGTH,
        energy_threshold_ratio=ENERGY_THRESHOLD_RATIO,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        drop_last=False,
    )

    results = {}
    for cfg in LOSS_CONFIGS:
        _, best_val = train_one_model(
            model_name=cfg["name"],
            loss_fn=cfg["loss_fn"],
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
        )
        results[cfg["name"]] = best_val

    print("\n" + "=" * 70)
    print("Training complete for both models")
    print("=" * 70)
    for name, best_val in results.items():
        print(f"{name}: best_val_loss = {best_val:.6f}")


if __name__ == "__main__":
    main()