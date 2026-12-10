"""Train the PyTorch models on synthetic spectra or an SDSS dataset."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.data import SpectraPreprocessor, create_dataset
from src.gpu_config import configure_gpu, get_device_info
from src.models import OUTPUT_LABELS, create_conv1d_spectra_model, create_spectra_model


def _make_dummy_data(n_samples: int, n_wavelengths: int, seed: int):
    rng = np.random.default_rng(seed)
    spectra = rng.standard_normal((n_samples, n_wavelengths), dtype=np.float32)
    labels = {
        "temperature": rng.uniform(4000, 10000, n_samples),
        "composition": rng.uniform(-2.5, 0.5, n_samples),
        "radial_velocity": rng.uniform(-300, 300, n_samples),
    }
    return spectra, labels


def _split_labels(labels: dict[str, np.ndarray], indices: np.ndarray) -> dict[str, np.ndarray]:
    return {name: values[indices] for name, values in labels.items()}


def _make_dataset(
    spectra: np.ndarray,
    labels: dict[str, np.ndarray],
    batch_size: int,
    model_type: str,
    *,
    shuffle: bool = True,
    pin_memory: bool = False,
):
    """Convert spectra to (batch, 1, wavelengths) for the Conv1D model."""
    if model_type == "conv1d":
        spectra = spectra[:, np.newaxis, :]
    return create_dataset(
        spectra, labels, batch_size, label_order=OUTPUT_LABELS,
        shuffle=shuffle, pin_memory=pin_memory,
    )


def _run_epoch(
    model: nn.Module,
    batches: DataLoader[tuple[torch.Tensor, ...]],
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, list[float]]:
    model.train(optimizer is not None)
    squared_error = torch.zeros(len(OUTPUT_LABELS), device=device)
    absolute_error = torch.zeros_like(squared_error)
    count = 0
    with torch.inference_mode() if optimizer is None else nullcontext():
        for spectra, targets in batches:
            spectra = spectra.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            predictions = model(spectra)
            residuals = torch.cat([predictions[name] for name in OUTPUT_LABELS], dim=1) - targets
            squared = residuals.square()
            if optimizer is not None:
                squared.mean(dim=0).sum().backward()
                optimizer.step()

            squared_error += squared.detach().sum(dim=0)
            absolute_error += residuals.detach().abs().sum(dim=0)
            count += len(spectra)

    return (squared_error.sum() / count).item(), (absolute_error / count).tolist()


def _save_checkpoint(path: Path, checkpoint: dict[str, object]) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            torch.save(checkpoint, handle)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def train(
    spectra_train: np.ndarray,
    labels_train: dict[str, np.ndarray],
    spectra_val: np.ndarray,
    labels_val: dict[str, np.ndarray],
    epochs: int = 50,
    batch_size: int = 32,
    output_dir: str | Path = "./models",
    model_type: str = "dense",
    learning_rate: float = 0.001,
    *,
    device: str = "auto",
    seed: int = 42,
):
    """Fit a PyTorch model and return the best model, its preprocessor, and epoch metrics."""
    if epochs < 1 or batch_size < 1 or not len(spectra_train) or not len(spectra_val):
        raise ValueError("Training requires positive epochs and batch size and two nonempty splits.")

    training_device = configure_gpu(device)
    use_cuda = training_device.type == "cuda"
    torch.manual_seed(seed)
    print(f"Training on {training_device}. Device info: {get_device_info()}")

    preprocessor = SpectraPreprocessor()
    train_spectra, train_labels = preprocessor.fit_transform(spectra_train, labels_train)
    val_spectra, val_labels = preprocessor.transform(spectra_val, labels_val)
    train_batches, _ = _make_dataset(
        train_spectra, train_labels, batch_size, model_type, pin_memory=use_cuda
    )
    val_batches, _ = _make_dataset(
        val_spectra, val_labels, batch_size, model_type, shuffle=False, pin_memory=use_cuda
    )

    input_shape = spectra_train.shape[1]
    factory = create_conv1d_spectra_model if model_type == "conv1d" else create_spectra_model
    model = factory(input_shape).to(training_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=5, min_lr=1e-7
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_path = output_dir / f"best_{model_type}_model.pt"
    final_path = output_dir / f"final_{model_type}_model.pt"
    scales = {
        "flux_mean": torch.as_tensor(preprocessor.flux_scaler.mean_),
        "flux_scale": torch.as_tensor(preprocessor.flux_scaler.scale_),
        "labels": {
            name: {
                "mean": float(np.asarray(preprocessor.label_scalers[name].mean_).item()),
                "scale": float(np.asarray(preprocessor.label_scalers[name].scale_).item()),
            }
            for name in OUTPUT_LABELS
        },
    }
    best_loss = float("inf")
    best_epoch = 0
    history: dict[str, list[float]] = {"loss": [], "val_loss": []}
    for name in OUTPUT_LABELS:
        history[f"{name}_mae"] = []
        history[f"val_{name}_mae"] = []

    with SummaryWriter(log_dir=str(output_dir / "logs" / model_type)) as writer:
        for epoch in range(1, epochs + 1):
            loss, mae = _run_epoch(model, train_batches, training_device, optimizer)
            val_loss, val_mae = _run_epoch(model, val_batches, training_device)
            if not np.isfinite(val_loss):
                raise ValueError("Validation loss is non-finite.")
            scheduler.step(val_loss)
            metrics = {"loss": loss, "val_loss": val_loss}
            for name, train_error, val_error in zip(OUTPUT_LABELS, mae, val_mae, strict=True):
                metrics[f"{name}_mae"] = train_error
                metrics[f"val_{name}_mae"] = val_error
            for name, value in metrics.items():
                history[name].append(value)
                writer.add_scalar(name, value, epoch)
            print(f"Epoch {epoch}/{epochs}  loss={loss:.4f}  val_loss={val_loss:.4f}")

            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                _save_checkpoint(best_path, {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "model_type": model_type,
                    "input_shape": input_shape,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "preprocessing": scales,
                })
            if epoch - best_epoch >= 10:
                break

    checkpoint = torch.load(best_path, map_location=training_device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    _save_checkpoint(final_path, checkpoint)
    print(f"Training complete. Best checkpoint: {best_path}. Final checkpoint: {final_path}")
    return model.eval(), preprocessor, history


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Train stellar spectra analyzer',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--epochs',        type=int,   default=50)
    parser.add_argument('--batch-size',    type=int,   default=32)
    parser.add_argument('--output-dir',    default='./models')
    parser.add_argument('--model-type',    choices=['dense', 'conv1d'], default='dense')
    parser.add_argument('--data-source',   choices=['dummy', 'sdss'],   default='dummy')
    parser.add_argument('--n-stars',       type=int,   default=1000)
    parser.add_argument('--min-snr',       type=float, default=10.0)
    parser.add_argument('--cache-dir',     default='data/raw')
    parser.add_argument('--sdss-snapshot', type=Path, help='Use a saved SDSS .npz dataset')
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--val-fraction',  type=float, default=0.15)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.sdss_snapshot is not None and args.data_source != 'sdss':
        parser.error('--sdss-snapshot requires --data-source sdss')

    if args.sdss_snapshot is not None:
        from src.sdss_loader import load_sdss_snapshot
        try:
            spectra_all, labels_all = load_sdss_snapshot(args.sdss_snapshot)
        except (OSError, ValueError, KeyError) as exc:
            parser.error(f'Cannot load SDSS snapshot {args.sdss_snapshot}: {exc}')
        print(f"Loaded {spectra_all.shape[0]} spectra from {args.sdss_snapshot}")
    elif args.data_source == 'sdss':
        print(f"Loading {args.n_stars} SDSS spectra (S/N ≥ {args.min_snr})…")
        from src.data import load_sdss_spectra
        spectra_all, labels_all = load_sdss_spectra(
            cache_dir=args.cache_dir, n_stars=args.n_stars, min_snr=args.min_snr,
        )
        print(f"  Loaded {spectra_all.shape[0]} spectra × {spectra_all.shape[1]} bins")
    else:
        n_wavelengths = 3748
        print(f"Generating {args.n_stars} synthetic spectra ({n_wavelengths} bins)…")
        spectra_all, labels_all = _make_dummy_data(args.n_stars, n_wavelengths, args.seed)

    if len(spectra_all) < 2:
        parser.error('Training requires at least two spectra for a training/validation split')

    # Train / validation split via sklearn for reproducible shuffling.
    train_indices, val_indices = train_test_split(
        np.arange(len(spectra_all)),
        test_size=args.val_fraction,
        random_state=args.seed,
    )
    train_indices = np.asarray(train_indices, dtype=np.intp)
    val_indices = np.asarray(val_indices, dtype=np.intp)

    train(
        spectra_all[train_indices], _split_labels(labels_all, train_indices),
        spectra_all[val_indices], _split_labels(labels_all, val_indices),
        epochs=args.epochs,
        batch_size=args.batch_size,
        output_dir=args.output_dir,
        model_type=args.model_type,
        learning_rate=args.learning_rate,
        device=args.device,
        seed=args.seed,
    )
