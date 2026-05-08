import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================================================
# Device helper
# =========================================================
def get_mps_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    raise RuntimeError("MPS not available")


# =========================================================
# Graph Attention
# =========================================================
class GraphAttentionLayer(nn.Module):
    def __init__(self, in_features, out_features, heads=4, dropout=0.1, alpha=0.2):
        super().__init__()
        self.heads = heads
        self.out_features = out_features

        self.W = nn.Linear(in_features, out_features * heads, bias=False)
        self.a = nn.Parameter(torch.empty(heads, 2 * out_features))
        nn.init.xavier_uniform_(self.a.unsqueeze(0))

        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(alpha)
        self.out_proj = nn.Linear(out_features * heads, out_features * heads)

    def forward(self, x):
        # x: (B, N, C)
        batch_size, num_nodes, _ = x.shape
        num_heads = self.heads
        out_dim = self.out_features

        Wh = self.W(x).view(batch_size, num_nodes, num_heads, out_dim)  # (B, N, H, D)

        a_left = (Wh * self.a[:, :out_dim]).sum(-1)    # (B, N, H)
        a_right = (Wh * self.a[:, out_dim:]).sum(-1)   # (B, N, H)

        e = self.leaky_relu(a_left.unsqueeze(2) + a_right.unsqueeze(1))  # (B, N, N, H)
        attn = F.softmax(e, dim=2)
        attn = self.dropout(attn)

        h = (attn.unsqueeze(-1) * Wh.unsqueeze(1)).sum(2)  # (B, N, H, D)
        h = h.reshape(batch_size, num_nodes, num_heads * out_dim)
        h = self.out_proj(h)
        return F.elu(h)


# =========================================================
# Spectrogram Encoder
# =========================================================
class SpecEncoder(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        c = base
        self.net = nn.Sequential(
            nn.Conv2d(1, c, kernel_size=3, stride=(2, 1), padding=1),
            nn.BatchNorm2d(c),
            nn.ELU(),

            nn.Conv2d(c, c * 2, kernel_size=3, stride=(2, 1), padding=1),
            nn.BatchNorm2d(c * 2),
            nn.ELU(),

            nn.Conv2d(c * 2, c * 4, kernel_size=3, stride=(2, 1), padding=1),
            nn.BatchNorm2d(c * 4),
            nn.ELU(),
        )
        self.out_channels = c * 4


# =========================================================
# Attention Pooling
# =========================================================
class AttentionPooling(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.attn = nn.Conv2d(channels, 1, kernel_size=1)

    def forward(self, x):
        # x: (B, N, C, Freq, Time)
        batch_size, num_nodes, channels, freq_bins, time_frames = x.shape

        x_flat = x.view(batch_size * num_nodes, channels, freq_bins, time_frames)
        attn = self.attn(x_flat)  # (B*N, 1, Freq, Time)
        attn = attn.view(batch_size * num_nodes, -1)
        attn = F.softmax(attn, dim=-1)
        attn = attn.view(batch_size * num_nodes, 1, freq_bins, time_frames)

        pooled = (x_flat * attn).sum(dim=(2, 3))  # (B*N, C)
        return pooled.view(batch_size, num_nodes, channels)


# =========================================================
# Mask Head
# =========================================================
class MaskHead(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels // 2),
            nn.ELU(),

            nn.Conv2d(channels // 2, channels // 4, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels // 4),
            nn.ELU(),

            nn.Conv2d(channels // 4, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x, size):
        x = self.net(x)
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return x


# =========================================================
# MRSTFT Loss
# =========================================================
class MultiResolutionSTFTLoss(nn.Module):
    def __init__(
        self,
        fft_sizes=(512, 1024, 2048),
        hop_sizes=(128, 256, 512),
        win_lengths=(512, 1024, 2048),
        sc_weight=0.5,
        mag_weight=0.5,
    ):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths
        self.sc_weight = sc_weight
        self.mag_weight = mag_weight

        for i, win_len in enumerate(win_lengths):
            self.register_buffer(f"window_{i}", torch.hann_window(win_len), persistent=False)

    def _stft_mag(self, x, n_fft, hop_length, win_length, window):
        # x: (B, N, L)
        batch_size, num_nodes, length = x.shape
        x_flat = x.reshape(batch_size * num_nodes, length)
        spec = torch.stft(
            x_flat,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window.to(x.device),
            center=True,
            return_complex=True,
        )
        mag = torch.abs(spec).clamp(min=1e-7)
        return mag

    def forward(self, estimated, target):
        total = 0.0
        num_res = len(self.fft_sizes)

        for i, (n_fft, hop, win) in enumerate(zip(self.fft_sizes, self.hop_sizes, self.win_lengths)):
            window = getattr(self, f"window_{i}")

            est_mag = self._stft_mag(estimated, n_fft, hop, win, window)
            tgt_mag = self._stft_mag(target, n_fft, hop, win, window)

            sc_num = torch.norm(tgt_mag - est_mag, p="fro")
            sc_den = torch.norm(tgt_mag, p="fro").clamp(min=1e-7)
            sc_loss = sc_num / sc_den

            mag_loss = F.l1_loss(torch.log(est_mag), torch.log(tgt_mag))

            total = total + self.sc_weight * sc_loss + self.mag_weight * mag_loss

        return total / num_res


# =========================================================
# SI-SDR
# =========================================================
def si_sdr_loss(est, tgt, eps=1e-8):
    tgt = tgt - tgt.mean(dim=-1, keepdim=True)
    est = est - est.mean(dim=-1, keepdim=True)

    dot = (est * tgt).sum(dim=-1, keepdim=True)
    s_target = dot * tgt / (tgt.pow(2).sum(dim=-1, keepdim=True) + eps)
    e_noise = est - s_target

    si_sdr = 10.0 * torch.log10(
        s_target.pow(2).sum(dim=-1) / (e_noise.pow(2).sum(dim=-1) + eps) + eps
    )
    return -si_sdr.mean()


# =========================================================
# Combined Loss
# =========================================================
class CombinedLoss(nn.Module):
    def __init__(self, mr=0.95, si=0.05):
        super().__init__()
        self.mr_weight = mr
        self.si_weight = si
        self.mrstft = MultiResolutionSTFTLoss()

    def forward(self, est, tgt):
        mr_loss = self.mrstft(est, tgt)
        si_loss = si_sdr_loss(est, tgt)
        return self.mr_weight * mr_loss + self.si_weight * si_loss


def build_loss_fn(mr=0.95, si=0.05):
    return CombinedLoss(mr, si)


# =========================================================
# Main Model
# =========================================================
class SpectrogramGATAudioSeparation(nn.Module):
    def __init__(self, n_fft=1024, hop_length=256, win_length=1024, base_channels=32):
        super().__init__()

        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length

        self.encoder = SpecEncoder(base=base_channels)
        channels = self.encoder.out_channels

        self.pool = AttentionPooling(channels)

        self.gat1 = GraphAttentionLayer(channels, 32, heads=4)
        self.gat2 = GraphAttentionLayer(32 * 4, channels, heads=1)

        self.scale = nn.Linear(channels, channels)
        self.bias = nn.Linear(channels, channels)

        self.mask_head = MaskHead(channels)

        self.register_buffer("window", torch.hann_window(win_length), persistent=False)

    def stft(self, x):
        # x: (B, N, L)
        batch_size, num_nodes, length = x.shape
        x = x.view(batch_size * num_nodes, length)

        spec = torch.stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window.to(x.device),
            center=True,
            return_complex=True,
        )
        freq_bins, time_frames = spec.shape[-2:]
        return spec.view(batch_size, num_nodes, freq_bins, time_frames)

    def istft(self, spec, length):
        # spec: (B, N, F, T)
        batch_size, num_nodes, freq_bins, time_frames = spec.shape
        spec = spec.view(batch_size * num_nodes, freq_bins, time_frames)

        wav = torch.istft(
            spec,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window.to(spec.device),
            center=True,
            length=length,
        )
        return wav.view(batch_size, num_nodes, length)

    def forward(self, x):
        # x: (B, N, L)
        batch_size, num_nodes, length = x.shape

        rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
        x_norm = x / rms

        spec = self.stft(x_norm)
        mag = torch.abs(spec)
        phase = torch.angle(spec)

        logmag = torch.log1p(mag)

        enc = self.encoder.net(logmag.view(batch_size * num_nodes, 1, *logmag.shape[-2:]))
        _, channels, freq_small, time_small = enc.shape
        enc = enc.view(batch_size, num_nodes, channels, freq_small, time_small)

        node_feat = self.pool(enc)

        g = self.gat1(node_feat)
        g = self.gat2(g)

        scale = torch.sigmoid(self.scale(g)).unsqueeze(-1).unsqueeze(-1)
        bias = self.bias(g).unsqueeze(-1).unsqueeze(-1)

        enc = enc * scale + bias

        mask = self.mask_head(enc.view(batch_size * num_nodes, channels, freq_small, time_small), mag.shape[-2:])
        mask = mask.view(batch_size, num_nodes, *mag.shape[-2:])

        pred_mag = mag * mask

        real = pred_mag * torch.cos(phase)
        imag = pred_mag * torch.sin(phase)
        pred_spec = torch.complex(real, imag)

        pred = self.istft(pred_spec, length)
        pred = pred * rms

        return pred, pred_mag, mag