# Spectra API

Run these commands from `apps/api/` with Python 3.14 available to uv.

```sh
uv sync --locked
uv run --locked uvicorn main:app --reload
```

The API listens at `http://127.0.0.1:8000`. It loads `data/processed/sdss.npz`
from the repository root at startup. To use a snapshot from another checkout,
set `SPECTRA_SNAPSHOT` to its absolute path when starting the server.

```sh
SPECTRA_SNAPSHOT=/absolute/path/to/sdss.npz uv run --locked uvicorn main:app --reload
```

The archive needs aligned `spectra`, `wavelength`, `plate`, `mjd`, and `fiberID`
arrays. Restart the server after replacing the snapshot. `/health` reports
process health. The browser can make GET requests from the local Astro origins
`http://localhost:4321` and `http://127.0.0.1:4321`.

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS 'http://127.0.0.1:8000/spectra?limit=5&offset=0'
```

See the [SDSS response contract](../../packages/shared-schemas/README.md#sdss-observations)
for pagination, errors, and units. The running API serves interactive docs at
`/docs` and the OpenAPI document at `/openapi.json`.
