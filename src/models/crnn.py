
import torch.nn as nn

from .cnn import ConvBlock


class CRNNClassifier(nn.Module):
    def __init__(
        self,
        in_channels=1,
        cnn_channels=(16, 32, 64),
        rnn_hidden_size=128,
        rnn_layers=1,
        bidirectional=True,
        dropout=0.3,
        rnn_dropout=0.0,
        num_classes=50
    ):
        super().__init__()

        if not cnn_channels or any(c <= 0 for c in cnn_channels):
            raise ValueError("Invalid cnn_channels")

        if rnn_hidden_size <= 0 or rnn_layers <= 0:
            raise ValueError("Invalid GRU configuration")

        if not 0 <= dropout < 1 or not 0 <= rnn_dropout < 1:
            raise ValueError("Invalid dropout")

        # 1. CNN Feature Extractor
        cnn_blocks = []
        current_channels = in_channels

        for out_channels in cnn_channels:
            cnn_blocks.append(
                ConvBlock(
                    in_channels=current_channels,
                    out_channels=out_channels
                )
            )
            current_channels = out_channels

        self.features = nn.Sequential(*cnn_blocks)

        # 2. GRU / Bidirectional GRU
        self.gru = nn.GRU(
            input_size=current_channels,
            hidden_size=rnn_hidden_size,
            num_layers=rnn_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=(
                rnn_dropout if rnn_layers > 1 else 0.0
            )
        )

        # 3. Output dimension of GRU
        rnn_output_size = rnn_hidden_size * (
            2 if bidirectional else 1
        )

        # 4. Classification Head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(
                in_features=rnn_output_size,
                out_features=num_classes
            )
        )

    def forward(self, x):
        # Input: [B, 1, n_mels, time_frames]

        # Step 1: CNN
        x = self.features(x)
        # [B, C, F, T]

        # Step 2: Pool over frequency
        x = x.mean(dim=2)
        # [B, C, T]

        # Step 3: Convert to sequence format
        x = x.transpose(1, 2).contiguous()
        # [B, T, C]

        # Step 4: GRU
        x, _ = self.gru(x)
        # [B, T, H * num_directions]

        # Step 5: Temporal mean pooling
        x = x.mean(dim=1)
        # [B, H * num_directions]

        # Step 6: Classification
        logits = self.classifier(x)
        # [B, num_classes]

        return logits
