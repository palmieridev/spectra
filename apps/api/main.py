import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated
from zipfile import BadZipFile
from zlib import error as DecompressionError

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from numpy.typing import NDArray
from pydantic import BaseModel

logger = logging.getLogger(__name__)
DEFAULT_SNAPSHOT = Path(__file__).resolve().parents[2] / "data" / "processed" / "sdss.npz"
SNAPSHOT_UNAVAILABLE = (
    "SDSS snapshot unavailable. Set SPECTRA_SNAPSHOT to a readable SDSS .npz file "
    "and restart the API."
)


class Observation(BaseModel):
    id: str
    plate: int
    mjd: int
    fiber_id: int


class ObservationPage(BaseModel):
    observations: list[Observation]


class Predictions(BaseModel):
    temperature_k: float
    metallicity_dex: float
    radial_velocity_km_s: float


class Spectrum(Observation):
    wavelength_angstrom: list[float]
    normalized_flux: list[float]
    predictions: Predictions | None


@dataclass
class Snapshot:
    observations: list[Observation]
    row_by_id: dict[str, int]
    wavelength: list[float]
    spectra: NDArray[np.floating | np.integer]

    @classmethod
    def load(cls, path: Path) -> Snapshot:
        archive = np.load(path, allow_pickle=False)
        if not isinstance(archive, np.lib.npyio.NpzFile):
            raise ValueError("expected an NPZ archive")

        with archive:
            spectra = archive["spectra"]
            wavelength = archive["wavelength"]
            id_columns = [archive[key] for key in ("plate", "mjd", "fiberID")]

        if not all(isinstance(array, np.ndarray) for array in (spectra, wavelength, *id_columns)):
            raise ValueError("expected NumPy arrays for spectrum, wavelength, and observation IDs")
        if (
            spectra.ndim != 2
            or wavelength.ndim != 1
            or wavelength.size == 0
            or spectra.shape[1] != wavelength.size
            or any(column.shape != (spectra.shape[0],) for column in id_columns)
        ):
            raise ValueError("spectrum, wavelength, and observation ID arrays do not align")
        if any(column.dtype.kind not in "iu" or (column <= 0).any() for column in id_columns):
            raise ValueError("observation IDs must contain positive integers")
        if any(
            array.dtype.kind not in "fiu" or not np.isfinite(array).all()
            for array in (spectra, wavelength)
        ):
            raise ValueError("wavelength and flux must contain finite real numbers")
        if not (wavelength[1:] > wavelength[:-1]).all():
            raise ValueError("wavelength grid must be increasing")

        observations = [
            Observation(id=f"{plate}-{mjd}-{fiber_id}", plate=plate, mjd=mjd, fiber_id=fiber_id)
            for plate, mjd, fiber_id in zip(*(column.tolist() for column in id_columns), strict=True)
        ]
        row_by_id = {observation.id: row for row, observation in enumerate(observations)}
        if len(row_by_id) != len(observations):
            raise ValueError("observation IDs must be unique")
        return cls(observations, row_by_id, wavelength.tolist(), spectra)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    path = Path(os.environ.get("SPECTRA_SNAPSHOT", DEFAULT_SNAPSHOT))
    try:
        app.state.snapshot = Snapshot.load(path)
    except (OSError, ValueError, KeyError, BadZipFile, EOFError, DecompressionError) as exc:
        logger.warning("Could not load SDSS snapshot %s: %s", path, exc)
        app.state.snapshot = None
    yield


app = FastAPI(title="Spectra API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:4321", "http://127.0.0.1:4321"],
    allow_methods=["GET"],
)


def get_snapshot(request: Request) -> Snapshot:
    snapshot = request.app.state.snapshot
    if snapshot is None:
        raise HTTPException(status_code=503, detail=SNAPSHOT_UNAVAILABLE)
    return snapshot


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/spectra", responses={503: {"description": "SDSS snapshot unavailable"}})
def list_spectra(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=100, description="Maximum observations to return")] = 50,
    offset: Annotated[int, Query(ge=0, le=2_147_483_647, description="Zero-based row offset")] = 0,
) -> ObservationPage:
    snapshot = get_snapshot(request)
    return ObservationPage(observations=snapshot.observations[offset : offset + limit])


@app.get(
    "/spectra/{id}",
    responses={
        404: {"description": "Unknown observation ID"},
        503: {"description": "SDSS snapshot unavailable"},
    },
)
def get_spectrum(id: str, request: Request) -> Spectrum:
    snapshot = get_snapshot(request)
    row = snapshot.row_by_id.get(id)
    if row is None:
        raise HTTPException(status_code=404, detail="SDSS observation not found")
    return Spectrum(
        **snapshot.observations[row].model_dump(),
        wavelength_angstrom=snapshot.wavelength,
        normalized_flux=snapshot.spectra[row].tolist(),
        predictions=None,
    )
