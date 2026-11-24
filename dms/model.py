from torch import nn

FEATURE_CHANNELS = 16
POOLED_SIZE = 4


class DrowsinessNet(nn.Module):
    """Small CNN: eye crop [B, 1, 32, 32] -> drowsiness logit [B, 1]."""

    def __init__(self, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, FEATURE_CHANNELS, kernel_size=3, padding=1),
            nn.BatchNorm2d(FEATURE_CHANNELS),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(POOLED_SIZE),
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(FEATURE_CHANNELS * POOLED_SIZE * POOLED_SIZE, 1)

    def forward(self, x):
        x = self.features(x).flatten(1)
        return self.head(self.dropout(x))


def build_model():
    return DrowsinessNet()
