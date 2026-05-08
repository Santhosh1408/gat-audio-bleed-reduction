import torch
import torch.nn as nn
import torch.nn.functional as F


def get_mps_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    raise RuntimeError("MPS not available")


class GraphAttentionLayer(nn.Module):
    """
    GAT layer over a frequency graph.

    Input:
        x: (B, N, C)
    Output:
        h: (B, N, heads * out_features)
    """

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

    def forward(self, x, adjacency_mask=None):
        batch_size, num_nodes, _ = x.shape
        num_heads = self.heads
        out_dim = self.out_features

        Wh = self.W(x).view(batch_size, num_nodes, num_heads, out_dim)  # (B, N, H, D)

        a_left = (Wh * self.a[:, :out_dim]).sum(-1)      # (B, N, H)
        a_right = (Wh * self.a[:, out_dim:]).sum(-1)     # (B, N, H)

        e = self.leaky_relu(a_left.unsqueeze(2) + a_right.unsqueeze(1))  # (B, N, N, H)

        if adjacency_mask is not None:
            mask = adjacency_mask.unsqueeze(0).unsqueeze(-1)  # (1, N, N, 1)
            e = e.masked_fill(~mask, float("-inf"))

        attn = F.softmax(e, dim=2)
        attn = self.dropout(attn)

        h = (attn.unsqueeze(-1) * Wh.unsqueeze(1)).sum(2)  # (B, N, H, D)
        h = h.reshape(batch_size, num_nodes, num_heads * out_dim)
        h = self.out_proj(h)
        return F.elu(h)


class FrequencyBinGATAudioSeparation(nn.Module):
    """
    3rd approach:
    - one frequency bin = one node
    - node feature = time trajectory across all 3 channels
    - GAT over frequency nodes
    - predict mask in spectrogram domain
    - reconstruct waveform with iSTFT

    Expected for 1-second chunk with:
        n_fft=1024, hop_length=256, win_length=1024
    STFT output:
        F = 513
        T = 87
    Node feature dim:
        3 * 87 = 261
    """

    def __init__(
        self,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        segment_length=22050,
        hidden_dim=128,
        gat_hidden=64,
        gat_heads=4,
        num_channels=3,
        connect_k=1,
        dropout=0.1,
    ):
        super().__init__()

        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.segment_length = segment_length
        self.hidden_dim = hidden_dim
        self.gat_hidden = gat_hidden
        self.gat_heads = gat_heads
        self.num_channels = num_channels
        self.connect_k = connect_k
        self.dropout = dropout

        self.num_freq_bins = n_fft // 2 + 1
        self.num_time_frames = self._infer_num_time_frames(segment_length)
        self.input_dim = num_channels * self.num_time_frames

        self.input_proj = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
        )

        self.gat1 = GraphAttentionLayer(
            in_features=hidden_dim,
            out_features=gat_hidden,
            heads=gat_heads,
            dropout=dropout,
        )

        self.gat2 = GraphAttentionLayer(
            in_features=gat_hidden * gat_heads,
            out_features=gat_hidden,
            heads=gat_heads,
            dropout=dropout,
        )

        self.gat3 = GraphAttentionLayer(
            in_features=gat_hidden * gat_heads,
            out_features=hidden_dim,
            heads=1,
            dropout=dropout,
        )

        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_channels * self.num_time_frames),
            nn.Sigmoid(),
        )

        self.register_buffer("window", torch.hann_window(win_length), persistent=False)
        self.register_buffer(
            "adjacency_mask",
            self.build_frequency_adjacency(self.num_freq_bins, connect_k),
            persistent=False,
        )

    def _infer_num_time_frames(self, length):
        dummy = torch.zeros(1, length)
        spec = torch.stft(
            dummy,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=torch.hann_window(self.win_length),
            center=True,
            return_complex=True,
        )
        return spec.shape[-1]

    def build_frequency_adjacency(self, num_freq_bins, connect_k=1):
        adj = torch.zeros(num_freq_bins, num_freq_bins, dtype=torch.bool)

        for f in range(num_freq_bins):
            adj[f, f] = True
            for k in range(1, connect_k + 1):
                if f - k >= 0:
                    adj[f, f - k] = True
                if f + k < num_freq_bins:
                    adj[f, f + k] = True

        return adj

    def stft(self, x):
        batch_size, num_nodes, length = x.shape
        x = x.reshape(batch_size * num_nodes, length)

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
        spec = spec.view(batch_size, num_nodes, freq_bins, time_frames)

        if time_frames != self.num_time_frames:
            raise ValueError(
                f"Unexpected number of time frames. "
                f"Expected {self.num_time_frames}, got {time_frames}."
            )

        return spec

    def istft(self, spec, length):
        batch_size, num_nodes, freq_bins, time_frames = spec.shape
        spec = spec.reshape(batch_size * num_nodes, freq_bins, time_frames)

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

    def build_frequency_node_features(self, logmag):
        # logmag: (B, 3, F, T)
        batch_size, num_channels, freq_bins, time_frames = logmag.shape
        node_feat = logmag.permute(0, 2, 1, 3).contiguous().view(
            batch_size, freq_bins, num_channels * time_frames
        )
        return node_feat

    def forward(self, x):
        """
        x: (B, 3, L)

        returns:
            pred      : (B, 3, L)
            pred_mag  : (B, 3, F, T)
            mag       : (B, 3, F, T)
            mask      : (B, 3, F, T)
        """
        batch_size, num_nodes, length = x.shape
        if num_nodes != self.num_channels:
            raise ValueError(f"Expected {self.num_channels} channels, got {num_nodes}")

        rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
        x_norm = x / rms

        spec = self.stft(x_norm)              # (B, 3, F, T)
        mag = torch.abs(spec)
        phase = torch.angle(spec)
        logmag = torch.log1p(mag)

        _, _, freq_bins, time_frames = logmag.shape

        node_feat = self.build_frequency_node_features(logmag)  # (B, F, 3*T)
        h0 = self.input_proj(node_feat)

        adj = self.adjacency_mask.to(x.device)

        h1 = self.gat1(h0, adjacency_mask=adj)
        h2 = self.gat2(h1, adjacency_mask=adj)
        h3 = self.gat3(h2, adjacency_mask=adj)

        h = h0 + h3

        mask_out = self.output_head(h)  # (B, F, 3*T)
        mask = mask_out.view(batch_size, freq_bins, self.num_channels, time_frames)
        mask = mask.permute(0, 2, 1, 3).contiguous()  # (B, 3, F, T)

        pred_mag = mag * mask

        real = pred_mag * torch.cos(phase)
        imag = pred_mag * torch.sin(phase)
        pred_spec = torch.complex(real, imag)

        pred = self.istft(pred_spec, length)
        pred = pred * rms

        return pred, pred_mag, mag, mask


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


class CombinedLoss(nn.Module):
    """
    Recommended for this task:
    spectrogram-domain supervision + waveform-domain supervision
    """

    def __init__(self, mr=0.7, si=0.3):
        super().__init__()
        self.mr_weight = mr
        self.si_weight = si
        self.mrstft = MultiResolutionSTFTLoss()

    def forward(self, est, tgt):
        mr_loss = self.mrstft(est, tgt)
        si_loss = si_sdr_loss(est, tgt)
        return self.mr_weight * mr_loss + self.si_weight * si_loss


def build_loss_fn(mr=0.7, si=0.3):
    return CombinedLoss(mr, si)


if __name__ == "__main__":
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    model = FrequencyBinGATAudioSeparation(
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        segment_length=22050,
        hidden_dim=128,
        gat_hidden=64,
        gat_heads=4,
        num_channels=3,
        connect_k=1,
        dropout=0.1,
    ).to(device)

    x = torch.randn(2, 3, 22050).to(device)
    y = torch.randn(2, 3, 22050).to(device)

    pred, pred_mag, mag, mask = model(x)

    print("Input shape     :", x.shape)
    print("Pred shape      :", pred.shape)
    print("Pred mag shape  :", pred_mag.shape)
    print("Input mag shape :", mag.shape)
    print("Mask shape      :", mask.shape)

    loss_fn = build_loss_fn(mr=0.9, si=0.1)
    loss = loss_fn(pred, y)
    print("Loss            :", loss.item())