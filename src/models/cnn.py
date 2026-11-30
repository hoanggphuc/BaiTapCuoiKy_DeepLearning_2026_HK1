import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            )
        )

    def forward(self, x):
        return self.block(x)


class CNNClassifier(nn.Module):
    def __init__(
        self,
        in_channels=1,
        channels=(16, 32, 64),
        num_classes=50,
        dropout=0.3
    ):
        super().__init__()

        if in_channels <= 0:
            raise ValueError("in_channels must be positive")

        if not channels or any(c <= 0 for c in channels):
            raise ValueError("channels must be positive")

        if num_classes <= 1:
            raise ValueError("num_classes must be > 1")

        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

        # 1. CNN Feature Extractor
        blocks = []
        current_channels = in_channels

        for out_channels in channels:
            blocks.append(
                ConvBlock(
                    in_channels=current_channels,
                    out_channels=out_channels
                )
            )
            current_channels = out_channels

        self.features = nn.Sequential(*blocks)

        # 2. Global Average Pooling
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # 3. Classification Head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(
                in_features=current_channels,
                out_features=num_classes
            )
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        logits = self.classifier(x)

        return logits
