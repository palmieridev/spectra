"""PyTorch models for stellar spectra analysis."""

from collections.abc import Sequence
from typing import override

from torch import Tensor, nn
from torch.nn import functional as F

OUTPUT_LABELS = ("temperature", "composition", "radial_velocity")


class _BatchNorm1d(nn.BatchNorm1d):
    @override
    def forward(self, input: Tensor) -> Tensor:
        if self.training and input.shape[0] == 1:
            # A final singleton batch cannot estimate variance.
            return F.batch_norm(
                input, self.running_mean, self.running_var, self.weight, self.bias,
                training=False, eps=self.eps,
            )
        return super().forward(input)


class _SpectraRegressor(nn.Module):
    def __init__(self, features: nn.Sequential, feature_count: int):
        super().__init__()
        self.features = features
        self.heads = nn.ModuleDict({
            name: nn.Sequential(nn.Linear(feature_count, 64), nn.ReLU(), nn.Linear(64, 1))
            for name in OUTPUT_LABELS
        })

    @override
    def forward(self, inputs: Tensor) -> dict[str, Tensor]:
        features = self.features(inputs)
        return {name: head(features) for name, head in self.heads.items()}


class SpectraAnalyzer(_SpectraRegressor):
    """Dense regressor taking spectra shaped (batch, wavelengths)."""

    def __init__(
        self,
        input_shape: int,
        hidden_units: Sequence[int] = (512, 256, 128),
        dropout_rate: float = 0.3,
    ):
        layers: list[nn.Module] = []
        width = input_shape
        for units in hidden_units:
            layers.extend([nn.Linear(width, units), nn.ReLU(), _BatchNorm1d(units), nn.Dropout(dropout_rate)])
            width = units
        super().__init__(nn.Sequential(*layers), width)


def create_spectra_model(
    input_shape: int,
    hidden_units: Sequence[int] = (512, 256, 128),
    dropout_rate: float = 0.3,
) -> SpectraAnalyzer:
    """Build the dense multi-task baseline."""
    return SpectraAnalyzer(input_shape, hidden_units, dropout_rate)


def create_conv1d_spectra_model(input_shape: int, dropout_rate: float = 0.3) -> nn.Module:
    """Build the Conv1D model taking spectra shaped (batch, 1, wavelengths)."""
    if input_shape < 64:
        raise ValueError("The Conv1D model requires at least 64 wavelength bins.")
    features = nn.Sequential(
        nn.Conv1d(1, 32, kernel_size=8, padding="same"),
        nn.ReLU(),
        nn.MaxPool1d(4),
        nn.Conv1d(32, 64, kernel_size=8, padding="same"),
        nn.ReLU(),
        nn.MaxPool1d(4),
        nn.Conv1d(64, 128, kernel_size=8, padding="same"),
        nn.ReLU(),
        nn.MaxPool1d(4),
        nn.Flatten(),
        nn.Linear(128 * (input_shape // 64), 512),
        nn.ReLU(),
        nn.Dropout(dropout_rate),
        nn.Linear(512, 256),
        nn.ReLU(),
    )
    return _SpectraRegressor(features, 256)
