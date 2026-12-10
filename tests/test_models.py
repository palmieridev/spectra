"""Tests for the PyTorch models and their training entry point."""

import numpy as np
import pytest
import torch

from src.models import OUTPUT_LABELS, SpectraAnalyzer, create_conv1d_spectra_model
from src.train import train


@pytest.mark.parametrize(
    ("factory", "input_shape"),
    [(SpectraAnalyzer, (4, 128)), (create_conv1d_spectra_model, (4, 1, 128))],
)
def test_models_produce_three_named_outputs(factory, input_shape):
    model = factory(128).eval()
    with torch.inference_mode():
        outputs = model(torch.zeros(input_shape))
    assert tuple(outputs) == OUTPUT_LABELS
    assert all(values.shape == (4, 1) for values in outputs.values())


def test_conv1d_architecture():
    model = create_conv1d_spectra_model(3748)
    assert sum(isinstance(layer, torch.nn.Conv1d) for layer in model.modules()) == 3
    assert sum(parameter.numel() for parameter in model.parameters()) < 5_000_000


@pytest.mark.parametrize("model_type", ["dense", "conv1d"])
def test_train_saves_loadable_checkpoints(tmp_path, model_type):
    rng = np.random.default_rng(42)
    spectra = rng.normal(size=(5, 128)).astype(np.float32)
    labels = {name: rng.normal(size=5) for name in OUTPUT_LABELS}

    model, preprocessor, history = train(
        spectra[:3],
        {name: values[:3] for name, values in labels.items()},
        spectra[3:],
        {name: values[3:] for name, values in labels.items()},
        epochs=1,
        batch_size=2,
        output_dir=tmp_path,
        model_type=model_type,
        device="cpu",
    )

    assert preprocessor.is_fitted
    assert np.isfinite(history["val_loss"][0])
    for prefix in ("best", "final"):
        checkpoint = torch.load(
            tmp_path / f"{prefix}_{model_type}_model.pt",
            map_location="cpu",
            weights_only=True,
        )
        assert checkpoint["input_shape"] == spectra.shape[1]
        assert tuple(checkpoint["preprocessing"]["labels"]) == OUTPUT_LABELS
        assert checkpoint["val_loss"] == history["val_loss"][0]
        model.load_state_dict(checkpoint["model_state_dict"])


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_conv1d_supports_cuda_backward():
    model = create_conv1d_spectra_model(128).cuda()
    outputs = model(torch.randn(2, 1, 128, device="cuda"))
    sum(values.square().mean() for values in outputs.values()).backward()
    assert all(parameter.grad is not None for parameter in model.parameters())
