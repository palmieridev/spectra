# Stellar Spectra Analyzer

A PyTorch project for predicting effective temperature, iron abundance `[Fe/H]`,
and radial velocity from SDSS stellar spectra.

The ML project lives in [`packages/ml/`](packages/ml/). The web and API apps live
in `apps/`, and [`packages/shared-schemas/`](packages/shared-schemas/) is the home
for shared data contracts. Run the Make commands below from the repository root.

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```bash
make install
make test
make gpu-info
```

The ML project uses CPython 3.14 and a uv-managed environment at
`packages/ml/.venv`. On Linux x86-64 the
lockfile selects the PyTorch CUDA 13.0 build. Training uses CUDA when available
and falls back to CPU. The training CLI accepts `--device cpu` or `--device cuda`
to select a device explicitly.

## Train a model

```bash
make smoke          # Two short synthetic runs, one per architecture
make train-dense    # Dense baseline on synthetic spectra
make train-conv1d   # 1D convolutional model on synthetic spectra
make train-sdss     # Conv1D on real SDSS spectra
```

`make train-sdss` uses `data/processed/sdss.npz` and fetches a sample if the file
is missing. `make fetch-sdss` refreshes the sample. See the
[SDSS data notes](docs/sdss-data.md) for selection, preprocessing, and dataset
options.

The dense model accepts spectra shaped `(batch, wavelengths)`. The Conv1D model
accepts `(batch, 1, wavelengths)`. Both return a dictionary of three labeled
outputs. Training uses Adam, a mean squared error per output, and validation
loss for learning-rate scheduling and early stopping. TensorBoard logs go under
`models/logs/`.

## Use a checkpoint

Each `.pt` checkpoint stores the model architecture and weights, optimizer and
scheduler state, and the training-set means and scales. The following loads a
checkpoint on CPU and predicts physical values from preprocessed spectra on
the same wavelength grid used for training.

Open a Python session from the repository root with
`uv run --directory packages/ml --locked python`.

```python
import torch

from src.models import create_conv1d_spectra_model, create_spectra_model

checkpoint = torch.load("../../models/best_conv1d_model.pt", map_location="cpu", weights_only=True)
factory = create_conv1d_spectra_model if checkpoint["model_type"] == "conv1d" else create_spectra_model
model = factory(checkpoint["input_shape"])
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# spectra is a 2D NumPy array of continuum-normalized spectra on the shared grid.
scales = checkpoint["preprocessing"]
inputs = (torch.as_tensor(spectra) - scales["flux_mean"]) / scales["flux_scale"]
if checkpoint["model_type"] == "conv1d":
    inputs = inputs.unsqueeze(1)

with torch.inference_mode():
    outputs = model(inputs.float())

predictions = {
    name: values.squeeze(1) * scales["labels"][name]["scale"] + scales["labels"][name]["mean"]
    for name, values in outputs.items()
}
```

Legacy Keras checkpoints require retraining with the PyTorch models. The labeled
SDSS dataset can be reused.

## Development

Run `make test` for the full suite, `make test-fast` for CPU-focused checks,
`make test-gpu` for CUDA checks, and `make test-cov` for a coverage report.
ML dependencies are declared in [`packages/ml/pyproject.toml`](packages/ml/pyproject.toml)
and locked in [`packages/ml/uv.lock`](packages/ml/uv.lock).

## References

- [PyTorch documentation](https://docs.pytorch.org/)
- [SDSS Data Release](https://www.sdss.org/)
- [Spectroscopic Analysis](https://arxiv.org/abs/1412.3556)

## License

MIT
