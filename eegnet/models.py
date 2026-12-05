"""EEGNet (Lawhern et al. 2018) in PyTorch, following Table 2 of the paper."""
import torch
import torch.nn as nn


class Conv2dWithConstraint(nn.Conv2d):
    """Conv2d whose per-filter L2 weight norm is capped at max_norm on every forward pass."""

    def __init__(self, *args, max_norm=1.0, **kwargs):
        self.max_norm = max_norm
        super().__init__(*args, **kwargs)

    def forward(self, x):
        self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super().forward(x)


class LinearWithConstraint(nn.Linear):
    """Linear layer with a max-norm constraint on each output unit's weight vector."""

    def __init__(self, *args, max_norm=0.25, **kwargs):
        self.max_norm = max_norm
        super().__init__(*args, **kwargs)

    def forward(self, x):
        self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super().forward(x)


class EEGNet(nn.Module):
    """
    Input:  (batch, 1, n_channels, n_samples)
    Output: (batch, n_classes) raw logits (use CrossEntropyLoss, no softmax here)

    kernel_length: temporal kernel of block 1. Paper: fs // 2 (64 at 128 Hz)
    """

    def __init__(self, n_channels, n_samples, n_classes=4, fs=250,
                 F1=8, D=2, F2=16, dropout_rate=0.5, kernel_length=None):
        super().__init__()
        k1 = kernel_length if kernel_length is not None else fs // 2
        k3 = max(1, round(0.5 * (fs / 4)))  # ~500 ms after the first /4 pooling

        # Block 1: temporal filters
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, k1), padding="same", bias=False),
            nn.BatchNorm2d(F1),
        )

        # Block 2: depthwise spatial filters (D per temporal filter)
        self.block2 = nn.Sequential(
            Conv2dWithConstraint(F1, F1 * D, (n_channels, 1), groups=F1,
                                 bias=False, max_norm=1.0),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout_rate),
        )

        # Block 3: separable conv = depthwise temporal + pointwise
        self.block3 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, k3), padding="same", groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout_rate),
        )

        # Infer classifier input size so any window length works
        was_training = self.training
        self.eval()
        with torch.no_grad():
            n_feat = self._extract_features(
                torch.zeros(1, 1, n_channels, n_samples)).flatten(1).shape[1]
        self.train(was_training)

        # Final classifier
        self.classifier = LinearWithConstraint(n_feat, n_classes, max_norm=0.25)

    def _extract_features(self, x):
        return self.block3(self.block2(self.block1(x)))

    def forward(self, x):
        return self.classifier(self._extract_features(x).flatten(1))
