"""CNN architectures for NeuroSense, written from scratch (no pretrained weights).

All models share the same interface:
    input : (batch, 1, 1024)   one z-scored DE vibration window
    output: (batch, num_classes) raw logits  (use with nn.CrossEntropyLoss)

Models
------
1. SimpleCNN      - small 2-conv baseline
2. CNN1D          - configurable 4-block CNN with Global Average Pooling
3. WDCNN          - wide first kernel + stride (known to work well on CWRU)
4. MultiScaleCNN  - parallel branches with different kernel sizes
5. ResNet1D       - residual blocks (deepest model)

Use get_cnn_model("name", ...) to build any of them.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------
class ConvBlock(nn.Module):
    """Conv1d -> BatchNorm -> ReLU -> (optional) MaxPool."""

    def __init__(self, in_ch, out_ch, kernel_size, stride=1, pool=2):
        super().__init__()
        layers = [
            nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride,
                      padding=kernel_size // 2, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool and pool > 1:
            layers.append(nn.MaxPool1d(pool))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class ResidualBlock(nn.Module):
    """Two Conv-BN layers with a skip connection (1x1 conv if shape changes)."""

    def __init__(self, in_ch, out_ch, kernel_size=7, stride=1):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride,
                               padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class Head(nn.Module):
    """Global average pooling + fully connected classifier."""

    def __init__(self, in_features, num_classes, hidden=64, dropout=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(in_features, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# ----------------------------------------------------------------------
# 1. SimpleCNN (baseline)
# ----------------------------------------------------------------------
class SimpleCNN(nn.Module):
    def __init__(self, num_classes=4, in_channels=1, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(in_channels, 16, 9, pool=4),
            ConvBlock(16, 32, 5, pool=4),
        )
        self.head = Head(32, num_classes, hidden=32, dropout=dropout)

    def forward(self, x):
        return self.head(self.features(x))


# ----------------------------------------------------------------------
# 2. CNN1D (configurable)
# ----------------------------------------------------------------------
class CNN1D(nn.Module):
    def __init__(self, num_classes=4, in_channels=1,
                 channels=(16, 32, 64, 128), kernel_sizes=(15, 9, 5, 3),
                 fc_hidden=64, dropout=0.5):
        super().__init__()
        assert len(channels) == len(kernel_sizes)
        layers, prev = [], in_channels
        for ch, k in zip(channels, kernel_sizes):
            layers.append(ConvBlock(prev, ch, k, pool=2))
            prev = ch
        self.features = nn.Sequential(*layers)
        self.head = Head(prev, num_classes, fc_hidden, dropout)

    def forward(self, x):
        return self.head(self.features(x))


# ----------------------------------------------------------------------
# 3. WDCNN (Wide first-layer Deep CNN)
# ----------------------------------------------------------------------
class WDCNN(nn.Module):
    """Large first kernel (64) with stride 16 acts like a learned filter bank
    and suppresses high-frequency noise; then small 3-kernels go deeper."""

    def __init__(self, num_classes=4, in_channels=1, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(in_channels, 16, 64, stride=16, pool=2),
            ConvBlock(16, 32, 3, pool=2),
            ConvBlock(32, 64, 3, pool=2),
            ConvBlock(64, 64, 3, pool=2),
            ConvBlock(64, 64, 3, pool=0),
        )
        self.head = Head(64, num_classes, hidden=100, dropout=dropout)

    def forward(self, x):
        return self.head(self.features(x))


# ----------------------------------------------------------------------
# 4. MultiScaleCNN
# ----------------------------------------------------------------------
class MultiScaleCNN(nn.Module):
    """Three parallel branches (small / medium / large kernels) capture
    fault patterns at different time scales; outputs are concatenated."""

    def __init__(self, num_classes=4, in_channels=1,
                 branch_kernels=(7, 21, 63), branch_channels=16, dropout=0.5):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                ConvBlock(in_channels, branch_channels, k, pool=2),
                ConvBlock(branch_channels, branch_channels * 2, k // 2 or 1, pool=2),
            )
            for k in branch_kernels
        ])
        merged = branch_channels * 2 * len(branch_kernels)
        self.fuse = nn.Sequential(
            ConvBlock(merged, 96, 3, pool=2),
            ConvBlock(96, 128, 3, pool=2),
        )
        self.head = Head(128, num_classes, hidden=64, dropout=dropout)

    def forward(self, x):
        outs = [b(x) for b in self.branches]
        n = min(o.shape[-1] for o in outs)  # lengths can differ by a sample
        x = torch.cat([o[..., :n] for o in outs], dim=1)
        return self.head(self.fuse(x))


# ----------------------------------------------------------------------
# 5. ResNet1D
# ----------------------------------------------------------------------
class ResNet1D(nn.Module):
    def __init__(self, num_classes=4, in_channels=1,
                 channels=(16, 32, 64, 128), blocks_per_stage=2, dropout=0.5):
        super().__init__()
        self.stem = ConvBlock(in_channels, channels[0], 15, stride=2, pool=2)
        stages, prev = [], channels[0]
        for i, ch in enumerate(channels):
            for b in range(blocks_per_stage):
                stride = 2 if (b == 0 and i > 0) else 1
                stages.append(ResidualBlock(prev, ch, stride=stride))
                prev = ch
        self.stages = nn.Sequential(*stages)
        self.head = Head(prev, num_classes, hidden=64, dropout=dropout)

    def forward(self, x):
        return self.head(self.stages(self.stem(x)))


# ----------------------------------------------------------------------
# Factory + helpers
# ----------------------------------------------------------------------
MODEL_REGISTRY = {
    "simple": SimpleCNN,
    "cnn1d": CNN1D,
    "wdcnn": WDCNN,
    "multiscale": MultiScaleCNN,
    "resnet1d": ResNet1D,
}


def get_cnn_model(name, **kwargs):
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](**kwargs)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    x = torch.randn(8, 1, 1024)
    for name in MODEL_REGISTRY:
        m = get_cnn_model(name).eval()
        y = m(x)
        assert y.shape == (8, 4), (name, y.shape)
        print(f"{name:11s} out={tuple(y.shape)}  params={count_parameters(m):,}")
