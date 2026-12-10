"""Tests for data loading and preprocessing."""

import pytest
import numpy as np

from src.data import SpectraPreprocessor, create_dataset


class TestSpectraPreprocessor:
    """Test data preprocessing pipeline."""

    @pytest.fixture
    def sample_data(self):
        """Create sample spectra and labels for testing."""
        n_samples = 100
        n_wavelengths = 3000
        spectra = np.random.randn(n_samples, n_wavelengths).astype(np.float32)
        labels = {
            'temperature': np.random.uniform(3000, 10000, n_samples),
            'composition': np.random.uniform(0, 1, n_samples),
            'radial_velocity': np.random.uniform(-300, 300, n_samples)
        }
        return spectra, labels

    def test_preprocessor_fit(self, sample_data):
        """Test preprocessor fitting on training data."""
        spectra, labels = sample_data
        preprocessor = SpectraPreprocessor()
        preprocessor.fit(spectra, labels)
        assert preprocessor.is_fitted
        assert 'temperature' in preprocessor.label_scalers
        assert 'composition' in preprocessor.label_scalers
        assert 'radial_velocity' in preprocessor.label_scalers

    def test_preprocessor_transform(self, sample_data):
        """Test normalization transformation."""
        spectra, labels = sample_data
        preprocessor = SpectraPreprocessor()
        preprocessor.fit(spectra, labels)

        norm_spectra, norm_labels = preprocessor.transform(spectra, labels)

        # Check shapes preserved
        assert norm_spectra.shape == spectra.shape
        assert norm_labels['temperature'].shape == labels['temperature'].shape

        # Check values are normalized (approximate mean=0, std=1)
        assert np.abs(norm_spectra.mean()) < 0.1
        assert np.abs(norm_spectra.std() - 1.0) < 0.1

    def test_preprocessor_fit_transform(self, sample_data):
        """Test fit and transform in one call."""
        spectra, labels = sample_data
        preprocessor = SpectraPreprocessor()
        norm_spectra, norm_labels = preprocessor.fit_transform(spectra, labels)

        assert norm_spectra.shape == spectra.shape
        assert norm_labels is not None

    def test_preprocessor_transform_without_fit_raises(self, sample_data):
        """Test that transform without fit raises error."""
        spectra, labels = sample_data
        preprocessor = SpectraPreprocessor()

        with pytest.raises(RuntimeError):
            preprocessor.transform(spectra, labels)

    def test_invalid_spectra_shape_raises(self, sample_data):
        """Test that invalid input shape raises error."""
        spectra, labels = sample_data
        preprocessor = SpectraPreprocessor()

        # 1D array instead of 2D
        with pytest.raises(ValueError):
            preprocessor.fit(spectra.flatten(), labels)


class TestDatasetCreation:
    """Test PyTorch dataset creation."""

    @pytest.fixture
    def normalized_data(self):
        """Create normalized data for dataset tests."""
        n_samples = 50
        n_wavelengths = 3000
        spectra = np.random.randn(n_samples, n_wavelengths).astype(np.float32)
        labels = {
            'temperature': np.random.uniform(3000, 10000, n_samples),
            'composition': np.random.uniform(0, 1, n_samples),
            'radial_velocity': np.random.uniform(-300, 300, n_samples)
        }
        return spectra, labels

    def test_dataset_creation(self, normalized_data):
        """Test dataset creation with proper batching."""
        spectra, labels = normalized_data
        dataset, label_keys = create_dataset(spectra, labels, batch_size=32)

        assert label_keys == ['composition', 'radial_velocity', 'temperature']

        batches = list(dataset)
        assert [len(batch_x) for batch_x, _ in batches] == [32, 18]
        assert batches[0][0].shape[1] == spectra.shape[1]
        assert batches[0][1].shape == (32, 3)

    def test_training_batches_match_model_output_order(self):
        from src.models import OUTPUT_LABELS
        from src.train import _make_dataset

        spectra = np.zeros((2, 8), dtype=np.float32)
        labels = {
            "composition": np.full(2, 2.0),
            "radial_velocity": np.full(2, 3.0),
            "temperature": np.full(2, 1.0),
        }

        dataset, label_keys = _make_dataset(spectra, labels, batch_size=2, model_type="conv1d")
        batch_x, batch_y = next(iter(dataset))

        assert label_keys == list(OUTPUT_LABELS)
        assert batch_x.shape == (2, 1, 8)
        for actual, name in zip(batch_y.T, OUTPUT_LABELS, strict=True):
            np.testing.assert_array_equal(actual.numpy(), labels[name])
