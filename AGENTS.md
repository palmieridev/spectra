# Spectra

## Project boundaries

- **ML (`packages/ml/`).** Owns data preparation, training, and inference with PyTorch on standard CPython 3.14. Its `src/`, `tests/`, and uv configuration live together. Use the root `Makefile` for commands that read or write repository-level data and models. The Dense and Conv1D models have been exercised on CPU and with CUDA on an RTX 4060.
- **Web (`apps/web/`).** Astro with strict TypeScript, managed by the root pnpm workspace. The web app will let people explore stars and their model-derived properties from JSON, with a possible 2D sky view later. Model execution and training belong to the ML layer.
- **API (`apps/api/`).** FastAPI on Python 3.14 with its own uv lockfile and environment. The scaffold exposes `GET /health`. Add prediction and data routes when needed. Keep PyTorch out of the API dependencies until an API feature requires it.
- **Shared schemas (`packages/shared-schemas/`).** Holds language-neutral JSON contracts for data exchanged between components.

## Local commands

| Area | Run from | Setup | Develop or run | Check |
| --- | --- | --- | --- | --- |
| ML | Repository root | `make install` | `make help` lists training and data commands | `make test` |
| Web | Repository root | `pnpm install --frozen-lockfile` | `pnpm --filter @spectra/web dev` | `pnpm --filter @spectra/web check` and `pnpm --filter @spectra/web build` |
| API | `apps/api/` | `uv sync --locked` | `uv run --locked uvicorn main:app --reload` | `curl -fsS http://127.0.0.1:8000/health` returns `{"status":"ok"}` |

Astro serves `/` on port 4321 by default. For a background dev server, use `pnpm --filter @spectra/web exec astro dev stop` to stop it.

## Data conventions

Keep local SDSS `.npz` training snapshots under `data/processed/` and model checkpoints under `models/`. Both are git-ignored. Model input is continuum-normalized flux on the shared 3,748-bin wavelength grid. Predicted properties are effective temperature in K, `[Fe/H]` in dex, and radial velocity in km/s. Identify SDSS observations by plate, MJD, and fiber ID.

See [README.md](README.md) for ML setup and model usage and [docs/sdss-data.md](docs/sdss-data.md) for SDSS sourcing and preprocessing.
