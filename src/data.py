"""Data loading and preprocessing for stellar spectra."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, overload

import numpy as np
from sklearn.preprocessing import StandardScaler

if TYPE_CHECKING:
    from torch import Tensor
    from torch.utils.data import DataLoader


class SpectraPreprocessor:
    """Preprocessor for stellar spectroscopic data."""

    def __init__(self):
        self.flux_scaler = StandardScaler()
        self.label_scalers: dict[str, StandardScaler] = {}
        self.is_fitted = False

    def fit(self, spectra: np.ndarray, labels: dict[str, np.ndarray]) -> SpectraPreprocessor:
        """Fit preprocessing scalers on training data.

        Args:
            spectra: Array of shape (n_samples, n_wavelengths) with flux values
            labels: Dict of label arrays with keys: 'temperature', 'composition', 'radial_velocity'
        """
        if spectra.ndim != 2:
            raise ValueError(f"Expected 2D spectra, got shape {spectra.shape}")

        # Fit flux scaler
        self.flux_scaler.fit(spectra)

        # Fit individual scalers for each label
        for label_name, label_values in labels.items():
            scaler = StandardScaler()
            scaler.fit(label_values.reshape(-1, 1))
            self.label_scalers[label_name] = scaler

        self.is_fitted = True
        return self

    @overload
    def transform(self, spectra: np.ndarray, labels: None = None) -> tuple[np.ndarray, None]: ...

    @overload
    def transform(
        self, spectra: np.ndarray, labels: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]: ...

    def transform(
        self, spectra: np.ndarray, labels: dict[str, np.ndarray] | None = None
    ) -> tuple[np.ndarray, dict[str, np.ndarray] | None]:
        """Transform spectra and labels using fitted scalers.

        Args:
            spectra: Array of shape (n_samples, n_wavelengths)
            labels: Optional dict of label arrays

        Returns:
            Tuple of (normalized_spectra, normalized_labels_dict or None)
        """
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted before transform()")

        # Normalize spectra
        normalized_spectra = np.asarray(self.flux_scaler.transform(spectra))

        # Normalize labels if provided
        normalized_labels: dict[str, np.ndarray] | None = None
        if labels is not None:
            normalized_labels = {}
            for label_name, label_values in labels.items():
                if label_name in self.label_scalers:
                    normalized = np.asarray(self.label_scalers[label_name].transform(
                        label_values.reshape(-1, 1)
                    )).ravel()
                    normalized_labels[label_name] = normalized

        return normalized_spectra, normalized_labels

    def fit_transform(
        self, spectra: np.ndarray, labels: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Fit and transform in one step."""
        self.fit(spectra, labels)
        return self.transform(spectra, labels)


def load_sdss_spectra(
    cache_dir: str = 'data/raw',
    n_stars: int = 1000,
    min_snr: float = 10.0,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Load SDSS stellar spectra and SSPP labels for training.

    Delegates to :func:`src.sdss_loader.load_sdss_spectra`, which queries
    the SDSS CAS for SEGUE/SSPP stars, downloads their BOSS spectra, and
    runs the full spectral preprocessing pipeline.

    Args:
        cache_dir: Directory created for compatibility with existing callers.
        n_stars:   Maximum number of spectra to download.
        min_snr:   Minimum median S/N per pixel (SSPP quality cut).

    Returns:
        Tuple of (spectra array of shape (n, n_wavelengths), labels dict).
        Labels dict has keys: ``'temperature'`` (Teff K),
        ``'composition'`` ([Fe/H] dex), ``'radial_velocity'`` (km/s).
    """
    from src.sdss_loader import load_sdss_spectra as _load
    return _load(cache_dir=cache_dir, n_stars=n_stars, min_snr=min_snr)


def create_dataset(
    spectra: np.ndarray,
    labels: dict[str, np.ndarray],
    batch_size: int = 32,
    *,
    label_order: Sequence[str] | None = None,
    shuffle: bool = True,
    pin_memory: bool = False,
) -> tuple[DataLoader[tuple[Tensor, ...]], list[str]]:
    """Batch spectra and float32 targets, with columns ordered by label name."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    label_keys = sorted(labels) if label_order is None else list(label_order)
    targets = np.column_stack([labels[name] for name in label_keys])
    dataset = TensorDataset(
        torch.as_tensor(spectra, dtype=torch.float32),
        torch.as_tensor(targets, dtype=torch.float32),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, pin_memory=pin_memory), label_keys
