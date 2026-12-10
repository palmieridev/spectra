"""Stellar spectra analyzer package."""

from src.preprocessing import (
    preprocess_spectrum,
    normalize_continuum,
    interpolate_to_grid,
    mask_bad_pixels,
    SDSS_WAVE_GRID,
)
from src.sdss_loader import SDSSLoader
from src.data import SpectraPreprocessor, create_dataset, load_sdss_spectra
from src.gpu_config import configure_gpu, get_device_info
from src.models import SpectraAnalyzer, create_conv1d_spectra_model, create_spectra_model

__all__ = [
    # Spectral preprocessing (no TF)
    'preprocess_spectrum',
    'normalize_continuum',
    'interpolate_to_grid',
    'mask_bad_pixels',
    'SDSS_WAVE_GRID',
    # SDSS data loader (no TF)
    'SDSSLoader',
    # Data loading and batching
    'SpectraPreprocessor',
    'load_sdss_spectra',
    'create_dataset',
    'configure_gpu',
    'get_device_info',
    'create_spectra_model',
    'create_conv1d_spectra_model',
    'SpectraAnalyzer',
]
