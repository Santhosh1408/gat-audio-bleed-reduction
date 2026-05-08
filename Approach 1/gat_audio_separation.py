"""
Graph Attention Network (GAT) for Audio Source Separation
==========================================================
Problem: Separate 3 overlapping audio signals from a batch of mixed inputs.
Input:  (batch_size=100, num_nodes=3, signal_length=22050)
Output: (batch_size=100, num_nodes=3, signal_length=22050)

Architecture Overview
---------------------
1. CNN Encoder      – extracts local temporal features per node
2. GAT Layers       – model inter-signal (inter-node) dependencies via
                      multi-head graph attention on a fully-connected graph
3. CNN Decoder      – reconstruct clean waveforms from attended features
4. SI-SDR Loss      – scale-invariant signal-to-distortion ratio objective

No external graph library required – the GAT is implemented from scratch
with standard PyTorch primitives.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam


# ---------------------------------------------------------------------------
# 1.  Multi-Head Graph Attention Layer (custom, no PyG dependency)
# ---------------------------------------------------------------------------

class GraphAttentionLayer(nn.Module):
    """
    One multi-head GAT layer operating on a *fully-connected* graph of N nodes.

    For every (i, j) pair the attention coefficient is:
        e_ij = LeakyReLU( a^T [W h_i || W h_j] )
        α_ij = softmax_j(e_ij)
        h_i' = σ( Σ_j α_ij · W h_j )

    When num_heads > 1 the heads are concatenated (intermediate layers)
    or averaged (final layer, set concat=False).

    Args:
        in_features  : feature dimension of each node embedding
        out_features : feature dimension *per head*
        num_heads    : number of attention heads
        concat       : if True concatenate heads, else average them
        dropout      : dropout on attention weights
        alpha        : negative slope for LeakyReLU
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_heads: int = 4,
        concat: bool = True,
        dropout: float = 0.1,
        alpha: float = 0.2,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.concat = concat

        # Shared linear projection W  (in_features → out_features * num_heads)
        self.W = nn.Linear(in_features, out_features * num_heads, bias=False)

        # Attention vector a: size 2 * out_features per head
        self.a = nn.Parameter(torch.empty(num_heads, 2 * out_features))
        nn.init.xavier_uniform_(self.a.unsqueeze(0))

        self.leaky_relu = nn.LeakyReLU(alpha)
        self.dropout = nn.Dropout(dropout)

        # Output projection when concatenating heads
        if concat:
            self.out_proj = nn.Linear(out_features * num_heads, out_features * num_heads)
        else:
            self.out_proj = nn.Linear(out_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, in_features)   node features

        Returns:
            h: (B, N, out_features * num_heads)  if concat
               (B, N, out_features)              if not concat
        """
        B, N, _ = x.shape
        H = self.num_heads
        F_ = self.out_features

        # Linear transform → (B, N, H, F_)
        Wh = self.W(x).view(B, N, H, F_)

        # Build attention logits for all (i, j) pairs in one shot
        # a_left  = a[:, :F_]  applied to node i
        # a_right = a[:, F_:]  applied to node j
        # Shape: (B, N, H)
        a_left  = (Wh * self.a[:, :F_]).sum(-1)   # (B, N, H)
        a_right = (Wh * self.a[:, F_:]).sum(-1)   # (B, N, H)

        # Broadcast to (B, N, N, H): e_ij = a_left_i + a_right_j
        e = a_left.unsqueeze(2) + a_right.unsqueeze(1)   # (B, N, N, H)
        e = self.leaky_relu(e)

        # Softmax over j (source nodes) → attention weights α (B, N, N, H)
        alpha = F.softmax(e, dim=2)
        alpha = self.dropout(alpha)

        # Aggregate:  h_i' = Σ_j α_ij · Wh_j
        # Wh: (B, N, H, F_) → (B, 1, N, H, F_) broadcast with alpha (B, N, N, H, 1)
        h = (alpha.unsqueeze(-1) * Wh.unsqueeze(1)).sum(2)  # (B, N, H, F_)

        if self.concat:
            h = h.reshape(B, N, H * F_)
        else:
            h = h.mean(dim=2)   # (B, N, F_)

        h = self.out_proj(h)
        return F.elu(h)


# ---------------------------------------------------------------------------
# 2.  CNN Encoder: raw waveform → latent feature map per node
# ---------------------------------------------------------------------------

class WaveformEncoder(nn.Module):
    """
    Lightweight 1-D CNN encoder.
    Converts (B, N, L) → (B, N, C, T) where T ≈ L / stride_product.

    We keep strides moderate so that temporal detail is preserved.
    """

    def __init__(self, in_channels: int = 1, base_channels: int = 64):
        super().__init__()
        C = base_channels
        # Total downsampling: 2 × 2 × 2 = 8×  →  22050 / 8 ≈ 2756 frames
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, C,     kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(C),
            nn.ELU(),
            nn.Conv1d(C,  C * 2, kernel_size=11, stride=2, padding=5),
            nn.BatchNorm1d(C * 2),
            nn.ELU(),
            nn.Conv1d(C * 2, C * 4, kernel_size=7,  stride=2, padding=3),
            nn.BatchNorm1d(C * 4),
            nn.ELU(),
            nn.Conv1d(C * 4, C * 4, kernel_size=5,  stride=1, padding=2),
            nn.BatchNorm1d(C * 4),
            nn.ELU(),
        )
        self.out_channels = C * 4   # 256 for base_channels=64

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, L)
        Returns:
            feats: (B, N, C, T)
        """
        B, N, L = x.shape
        x = x.reshape(B * N, 1, L)          # treat each node independently
        feats = self.net(x)                  # (B*N, C, T)
        _, C, T = feats.shape
        feats = feats.reshape(B, N, C, T)
        return feats


# ---------------------------------------------------------------------------
# 3.  CNN Decoder: latent feature map → reconstructed waveform per node
# ---------------------------------------------------------------------------

class WaveformDecoder(nn.Module):
    """
    Transposed-conv decoder that mirrors the encoder strides.
    Crops / pads output to exactly match the original signal length.
    """

    def __init__(self, in_channels: int = 256, base_channels: int = 64):
        super().__init__()
        C = base_channels
        self.net = nn.Sequential(
            nn.ConvTranspose1d(in_channels, C * 4, kernel_size=5,  stride=1, padding=2),
            nn.BatchNorm1d(C * 4),
            nn.ELU(),
            nn.ConvTranspose1d(C * 4, C * 2, kernel_size=7,  stride=2, padding=3, output_padding=1),
            nn.BatchNorm1d(C * 2),
            nn.ELU(),
            nn.ConvTranspose1d(C * 2, C,     kernel_size=11, stride=2, padding=5, output_padding=1),
            nn.BatchNorm1d(C),
            nn.ELU(),
            nn.ConvTranspose1d(C,     1,      kernel_size=15, stride=2, padding=7, output_padding=1),
        )

    def forward(self, feats: torch.Tensor, target_length: int) -> torch.Tensor:
        """
        Args:
            feats:         (B, N, C, T)
            target_length: original signal length L
        Returns:
            waveforms: (B, N, L)
        """
        B, N, C, T = feats.shape
        x = feats.reshape(B * N, C, T)
        x = self.net(x)                      # (B*N, 1, L')
        x = x[:, 0, :]                       # (B*N, L')

        # Crop or pad to exactly target_length
        L_ = x.shape[-1]
        if L_ > target_length:
            x = x[:, :target_length]
        elif L_ < target_length:
            x = F.pad(x, (0, target_length - L_))

        x = x.reshape(B, N, target_length)
        return x


# ---------------------------------------------------------------------------
# 4.  Full GAT Audio Separation Model
# ---------------------------------------------------------------------------

class GATAudioSeparation(nn.Module):
    """
    End-to-end Graph Attention Network for blind audio source separation.

    Pipeline:
        mixed waveforms (B, N, L)
          └─ Normalize per sample
          └─ WaveformEncoder    → (B, N, C_enc, T)
          └─ Temporal pooling   → (B, N, C_enc)   [node feature vectors]
          └─ GAT Layer 1        → (B, N, gat_dim)
          └─ GAT Layer 2        → (B, N, gat_dim)
          └─ Feature modulation : scale encoder features with GAT output
          └─ WaveformDecoder    → (B, N, L)

    The GAT operates on a fully-connected graph (all 3 nodes attend to
    each other) which is appropriate since all signals are globally mixed.

    Args:
        num_nodes    : number of audio sources / graph nodes (3)
        signal_length: waveform length (22050)
        base_channels: CNN channel multiplier (64)
        gat_heads    : attention heads in each GAT layer (4)
        gat_dim      : hidden dim per head (64)
    """

    def __init__(
        self,
        num_nodes: int = 3,
        signal_length: int = 22050,
        base_channels: int = 64,
        gat_heads: int = 4,
        gat_dim: int = 64,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.signal_length = signal_length

        # --- Encoder ---
        self.encoder = WaveformEncoder(in_channels=1, base_channels=base_channels)
        enc_channels = self.encoder.out_channels   # 256

        # --- GAT stack ---
        # Layer 1: enc_channels → gat_dim*gat_heads  (concat=True)
        self.gat1 = GraphAttentionLayer(
            in_features=enc_channels,
            out_features=gat_dim,
            num_heads=gat_heads,
            concat=True,
            dropout=0.1,
        )
        gat1_out = gat_dim * gat_heads   # 256

        # Layer 2: gat1_out → enc_channels  (avg over heads → same dim as encoder)
        self.gat2 = GraphAttentionLayer(
            in_features=gat1_out,
            out_features=enc_channels,
            num_heads=gat_heads,
            concat=False,     # average heads → (B, N, enc_channels)
            dropout=0.1,
        )

        # --- Feature modulation gate ---
        # Combines encoder features + GAT context via channel-wise scaling
        self.modulate = nn.Sequential(
            nn.Linear(enc_channels, enc_channels),
            nn.Sigmoid(),
        )

        # --- Decoder ---
        self.decoder = WaveformDecoder(in_channels=enc_channels, base_channels=base_channels)

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, L)  – batch of mixed audio signals
        Returns:
            out: (B, N, L) – separated clean signals
        """
        B, N, L = x.shape

        # 1. Per-sample RMS normalisation (prevents scale dominance)
        rms = x.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-8)
        x_norm = x / rms                      # (B, N, L)

        # 2. Encode every node independently
        feats = self.encoder(x_norm)          # (B, N, C, T)
        _, _, C, T = feats.shape

        # 3. Temporal average pooling → node feature vectors for GAT
        node_feats = feats.mean(-1)           # (B, N, C)

        # 4. Graph Attention
        g1 = self.gat1(node_feats)            # (B, N, C)
        g2 = self.gat2(g1)                    # (B, N, C)

        # 5. Modulate encoder features with GAT context
        gate = self.modulate(g2)              # (B, N, C)  ∈ [0,1]
        gate = gate.unsqueeze(-1)             # (B, N, C, 1)
        feats_gated = feats * gate            # broadcast over T → (B, N, C, T)

        # 6. Decode to waveforms
        out = self.decoder(feats_gated, L)    # (B, N, L)

        # 7. Restore original scale
        out = out * rms

        return out


# ---------------------------------------------------------------------------
# 5.  Loss Functions
# ---------------------------------------------------------------------------

def si_sdr_loss(estimated: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Scale-Invariant Signal-to-Distortion Ratio loss.
    Averaged over batch and nodes; negated so minimisation = maximisation.

    Args:
        estimated: (B, N, L)
        target:    (B, N, L)
    Returns:
        scalar loss
    """
    # Zero-mean
    target    = target    - target.mean(-1, keepdim=True)
    estimated = estimated - estimated.mean(-1, keepdim=True)

    # Optimal scaling
    dot       = (estimated * target).sum(-1, keepdim=True)
    s_target  = dot * target / (target.pow(2).sum(-1, keepdim=True) + eps)
    e_noise   = estimated - s_target

    si_sdr = 10 * torch.log10(
        s_target.pow(2).sum(-1) / (e_noise.pow(2).sum(-1) + eps) + eps
    )
    return -si_sdr.mean()


def combined_loss(
    estimated: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 0.5,
) -> torch.Tensor:
    """Weighted combination of SI-SDR and L1 losses."""
    return alpha * si_sdr_loss(estimated, target) + (1 - alpha) * F.l1_loss(estimated, target)


# ---------------------------------------------------------------------------
# 6.  Training Step (one batch)
# ---------------------------------------------------------------------------

def train_step(
    model: GATAudioSeparation,
    optimizer: torch.optim.Optimizer,
    mixed: torch.Tensor,
    clean: torch.Tensor,
) -> float:
    """
    Single supervised training step.

    Args:
        model:     GATAudioSeparation
        optimizer: any PyTorch optimizer
        mixed:     (B, N, L) – noisy/mixed input
        clean:     (B, N, L) – ground-truth clean signals
    Returns:
        loss value (float)
    """
    model.train()
    optimizer.zero_grad()
    estimated = model(mixed)
    loss = combined_loss(estimated, clean)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
    optimizer.step()
    return loss.item()


# ---------------------------------------------------------------------------
# 7.  Toy Dataset
# ---------------------------------------------------------------------------

class ToyAudioDataset(torch.utils.data.Dataset):
    """
    Synthetic supervised dataset for 3-source audio separation.

    Each sample contains:
      - mixed  : (3, L)  every node hears the same superposition of all sources
      - clean  : (3, L)  ground-truth individual sources

    Sources (one per node / graph node):
      Node 0 – pure sinusoid  (A4 = 440 Hz)
      Node 1 – amplitude-modulated tone  (880 Hz carrier, 5 Hz AM)
      Node 2 – sawtooth-like harmonic stack  (220 Hz fundamental + 3 overtones)

    Per-sample variation is introduced by:
      • randomised amplitude  ∈ [0.5, 1.0]   per source
      • randomised phase      ∈ [0, 2π]      per source
      • small additive white noise            on the mix  (SNR ≈ 20 dB)

    Args:
        num_samples  : number of (mixed, clean) pairs to generate
        signal_length: waveform length in samples  (default 22050 = 1 s @ 22 kHz)
        sample_rate  : used only for frequency maths  (default 22050 Hz)
        noise_std    : std of Gaussian noise added to each mixed channel
        seed         : for reproducibility; None = non-deterministic
    """

    def __init__(
        self,
        num_samples: int = 200,
        signal_length: int = 22050,
        sample_rate: int = 22050,
        noise_std: float = 0.02,
        seed: int | None = 0,
    ):
        super().__init__()
        self.num_samples   = num_samples
        self.signal_length = signal_length
        self.sample_rate   = sample_rate
        self.noise_std     = noise_std

        # Time axis  (1 second)
        self.t = torch.linspace(0, signal_length / sample_rate, signal_length)

        # Deterministic RNG for reproducibility
        rng = torch.Generator()
        if seed is not None:
            rng.manual_seed(seed)

        # Pre-generate per-sample random amplitudes and phases  (faster __getitem__)
        self.amplitudes = torch.empty(num_samples, 3).uniform_(0.5, 1.0, generator=rng)
        self.phases     = torch.empty(num_samples, 3).uniform_(0,   2 * math.pi, generator=rng)
        self.noise_data = torch.randn(num_samples, 3, signal_length, generator=rng) * noise_std

    # ------------------------------------------------------------------
    def _make_source(self, source_idx: int, amp: float, phase: float) -> torch.Tensor:
        """Return one clean source waveform of shape (L,)."""
        t = self.t
        if source_idx == 0:
            # Node 0: pure sinusoid at 440 Hz  (A4)
            return amp * torch.sin(2 * math.pi * 440 * t + phase)

        elif source_idx == 1:
            # Node 1: amplitude-modulated tone  (880 Hz carrier, 5 Hz AM envelope)
            carrier   = torch.sin(2 * math.pi * 880 * t + phase)
            envelope  = 0.5 * (1 + torch.sin(2 * math.pi * 5 * t))
            return amp * envelope * carrier

        else:
            # Node 2: sawtooth-approximated via harmonic stack (220 Hz fundamental)
            #   sawtooth(t) ≈ Σ_{k=1}^{4}  (-1)^{k+1} / k  * sin(2π k f t)
            wave = torch.zeros_like(t)
            f0   = 220.0
            for k in range(1, 5):
                wave += ((-1) ** (k + 1) / k) * torch.sin(2 * math.pi * k * f0 * t + phase)
            return amp * wave

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        """
        Returns:
            mixed : (3, L)  – mixed input  (same mix broadcast to all 3 nodes)
            clean : (3, L)  – ground-truth separated signals
        """
        amps   = self.amplitudes[idx]   # (3,)
        phases = self.phases[idx]       # (3,)

        # Build clean sources
        sources = torch.stack([
            self._make_source(i, amps[i].item(), phases[i].item())
            for i in range(3)
        ])  # (3, L)

        # Mix: superimpose all sources, then broadcast to every node
        mixture = sources.sum(0, keepdim=True).expand(3, -1)  # (3, L)

        # Add independent channel noise
        noisy_mix = mixture + self.noise_data[idx]

        return noisy_mix, sources   # (mixed, clean)


def make_dataloaders(
    train_size: int = 800,
    val_size:   int = 200,
    batch_size: int = 16,
    signal_length: int = 22050,
    noise_std: float = 0.02,
    num_workers: int = 0,
):
    """
    Build train and validation DataLoaders from the toy dataset.

    Args:
        train_size    : number of training samples
        val_size      : number of validation samples
        batch_size    : mini-batch size
        signal_length : waveform length
        noise_std     : additive noise standard deviation
        num_workers   : DataLoader workers (0 = main process, safe on all OS)

    Returns:
        train_loader, val_loader
    """
    train_ds = ToyAudioDataset(
        num_samples=train_size, signal_length=signal_length,
        noise_std=noise_std, seed=0,
    )
    val_ds = ToyAudioDataset(
        num_samples=val_size, signal_length=signal_length,
        noise_std=noise_std, seed=42,          # different seed → unseen samples
    )
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
    )
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# 8.  Model summary helper
# ---------------------------------------------------------------------------

def print_architecture(model: GATAudioSeparation):
    """Print a readable breakdown of the model architecture."""
    print("\n" + "=" * 55)
    print("GATAudioSeparation Architecture")
    print("=" * 55)
    for name, module in model.named_children():
        n_params = sum(p.numel() for p in module.parameters())
        print(f"  {name:<20} {type(module).__name__:<25} {n_params:>10,} params")
    total = sum(p.numel() for p in model.parameters())
    print("-" * 55)
    print(f"  {'TOTAL':<20} {'':<25} {total:>10,} params")


# ---------------------------------------------------------------------------
# 9.  Full training loop
# ---------------------------------------------------------------------------

def run_training(
    epochs:       int = 5,
    batch_size:   int = 8,
    signal_length: int = 22050,
    lr:           float = 1e-3,
    train_size:   int = 80,    # small for quick demo
    val_size:     int = 20,
):
    """
    End-to-end training loop using the toy dataset.

    Prints per-epoch train loss, validation loss, and mean SI-SDR.
    """
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Data ---
    train_loader, val_loader = make_dataloaders(
        train_size=train_size, val_size=val_size,
        batch_size=batch_size, signal_length=signal_length,
    )

    # --- Model ---
    model = GATAudioSeparation(
        num_nodes=3, signal_length=signal_length,
        base_channels=64, gat_heads=4, gat_dim=64,
    ).to(device)
    optimizer = Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    print("=" * 60)
    print("Training GATAudioSeparation on toy sinusoidal dataset")
    print("=" * 60)
    print(f"  Train samples : {train_size}   Val samples : {val_size}")
    print(f"  Batch size    : {batch_size}   Epochs      : {epochs}")
    print(f"  Signal length : {signal_length}   Device   : {device}")
    print(f"  Parameters    : {sum(p.numel() for p in model.parameters()):,}")
    print()

    for epoch in range(1, epochs + 1):
        # -- train --
        model.train()
        train_losses = []
        for mixed, clean in train_loader:
            mixed, clean = mixed.to(device), clean.to(device)
            loss = combined_loss(model(mixed), clean)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_losses.append(loss.item())

        # -- validate --
        model.eval()
        val_losses, val_sisdrs = [], []
        with torch.no_grad():
            for mixed, clean in val_loader:
                mixed, clean = mixed.to(device), clean.to(device)
                est = model(mixed)
                val_losses.append(combined_loss(est, clean).item())
                val_sisdrs.append(-si_sdr_loss(est, clean).item())

        scheduler.step()

        print(
            f"  Epoch {epoch:02d}/{epochs}"
            f"  | train loss {sum(train_losses)/len(train_losses):.4f}"
            f"  | val loss {sum(val_losses)/len(val_losses):.4f}"
            f"  | val SI-SDR {sum(val_sisdrs)/len(val_sisdrs):.2f} dB"
            f"  | lr {scheduler.get_last_lr()[0]:.2e}"
        )

    print("\nTraining complete.")
    return model


# ---------------------------------------------------------------------------
# 10.  Quick smoke-test (shape + one-batch sanity)
# ---------------------------------------------------------------------------

def smoke_test():
    """Verify shapes and a single forward/backward pass with toy data."""
    torch.manual_seed(7)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    SIG_LEN = 22050
    BATCH   = 4

    # --- One batch from the dataset ---
    ds      = ToyAudioDataset(num_samples=BATCH, signal_length=SIG_LEN, seed=1)
    mixed   = torch.stack([ds[i][0] for i in range(BATCH)]).to(device)  # (4,3,L)
    clean   = torch.stack([ds[i][1] for i in range(BATCH)]).to(device)  # (4,3,L)

    model     = GATAudioSeparation(signal_length=SIG_LEN).to(device)
    optimizer = Adam(model.parameters(), lr=1e-3)

    # Forward
    model.eval()
    with torch.no_grad():
        output = model(mixed)

    print("=" * 60)
    print("Smoke test")
    print("=" * 60)
    print(f"  Dataset size        : {len(ds)} samples")
    print(f"  mixed  shape        : {tuple(mixed.shape)}")
    print(f"  clean  shape        : {tuple(clean.shape)}")
    print(f"  output shape        : {tuple(output.shape)}")
    assert output.shape == (BATCH, 3, SIG_LEN), "Shape mismatch!"
    print("  Shape check         : PASSED ✓")

    # Confirm source statistics differ (sanity: sources are distinct)
    for i in range(3):
        src = clean[0, i]
        print(f"  Source {i} | mean={src.mean():.4f}  std={src.std():.4f}  "
              f"min={src.min():.4f}  max={src.max():.4f}")

    # One training step
    loss = train_step(model, optimizer, mixed, clean)
    print(f"\n  One training step   : loss = {loss:.4f}")

    # Full spec batch (100, 3, 22050)
    big_ds     = ToyAudioDataset(num_samples=100, signal_length=SIG_LEN, seed=99)
    big_loader = torch.utils.data.DataLoader(big_ds, batch_size=100)
    big_mixed, big_clean = next(iter(big_loader))
    big_mixed  = big_mixed.to(device)
    model.eval()
    with torch.no_grad():
        big_out = model(big_mixed)
    print(f"  Full spec input     : {tuple(big_mixed.shape)}")
    print(f"  Full spec output    : {tuple(big_out.shape)}")
    assert big_out.shape == (100, 3, SIG_LEN)
    print("  Spec (100,3,22050)  : PASSED ✓")


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # 1. Quick shape / sanity checks
    smoke_test()

    # 2. Short training run on toy data (adjust epochs/sizes for longer runs)
    trained_model = run_training(
        epochs=5,
        batch_size=8,
        signal_length=22050,
        lr=1e-3,
        train_size=80,
        val_size=20,
    )

    # 3. Architecture summary
    print_architecture(trained_model)