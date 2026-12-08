import torch
import torch.nn as nn


class SEBlock(nn.Module):
    """Squeeze-and-Excitation: learn a weight for each feature channel."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        if channels <= 0 or reduction <= 0:
            raise ValueError("channels and reduction must be positive")

        mid = max(8, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.GELU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, F, T] -> channel weights [B, C, 1, 1]
        weights = self.fc(x.mean(dim=(-2, -1))).unsqueeze(-1).unsqueeze(-1)
        return x * weights

class ConvBlock1Branch(nn.Module):
    """Two 3x3 convolutions followed by SE and 2x2 max pooling."""

    def __init__(self, in_ch: int, out_ch: int, time_pool: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            SEBlock(out_ch),
            nn.MaxPool2d(kernel_size=(2, time_pool), stride=(2, time_pool)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class AttentivePooling(nn.Module):
    """Learn attention weights along time and compute a weighted mean."""

    def __init__(self, dim: int):
        super().__init__()
        if dim < 2:
            raise ValueError("dim must be at least 2")
        self.attn = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D] -> weights: [B, T, 1]
        weights = torch.softmax(self.attn(x), dim=1)
        return (x * weights).sum(dim=1)  # [B, D]

class SingleBranchCRNN(nn.Module):
    """4 double-conv SE blocks -> projection -> 2-layer BiGRU -> attention -> logits."""

    def __init__(
        self,
        n_mels: int = 128,
        n_classes: int = 50,
        channels=(32, 64, 128),
        time_pools=(2, 2, 2),
        rnn_hidden: int = 128,
        dropout_rate: float = 0.35,
    ):
        super().__init__()
        assert len(channels) == len(time_pools), "channels and time_pools must have the same length"
        n_blocks = len(channels)
        if n_mels < 16:
            raise ValueError("n_mels must be >= 16 for four 2x2 max-pooling blocks")
        if n_classes <= 1 or rnn_hidden <= 0:
            raise ValueError("n_classes must be > 1, and rnn_hidden must be positive")
        if not 0 <= dropout_rate < 1:
            raise ValueError("dropout_rate must be in [0, 1)")

        self.n_mels = n_mels
        blocks, c_in = [], 1
        for c_out, tp in zip(channels, time_pools):
            blocks.append(ConvBlock1Branch(c_in, c_out, time_pool=tp))
            c_in = c_out
        self.cnn = nn.Sequential(*blocks)

        freq_dim = n_mels // (2 ** n_blocks)
        in_proj = channels[-1] * freq_dim
        self.proj = nn.Sequential(
            nn.Linear(in_proj, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout_rate),
        )

        self.gru = nn.GRU(
            input_size=256,
            hidden_size=rnn_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout_rate,
        )

        out_dim = rnn_hidden * 2
        self.pool = AttentivePooling(out_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(out_dim, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 1, n_mels, T]
        if x.ndim != 4 or x.shape[1] != 1 or x.shape[2] != self.n_mels:
            raise ValueError(
                f"Expected [B, 1, {self.n_mels}, T], got {tuple(x.shape)}"
            )
        if x.shape[3] < 16:
            raise ValueError("Time dimension must be >= 16 for four 2x2 pools")

        h = self.cnn(x)  # [B, 256, floor(n_mels/16), floor(T/16)]
        b, c, f, t = h.shape
        seq = h.permute(0, 3, 1, 2).reshape(b, t, c * f)  # [B, T/16, 256*F/16]
        seq = self.proj(seq)  # [B, T/16, 256]
        gru_out, _ = self.gru(seq)  # [B, T/16, 2*rnn_hidden]
        feat = self.pool(gru_out)  # [B, 2*rnn_hidden]
        logits = self.classifier(feat)  # [B, n_classes]
        return logits