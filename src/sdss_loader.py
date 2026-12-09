"""SDSS spectroscopic data loader.

Provides :class:`SDSSLoader`, which wraps ``astroquery.sdss.SDSS`` to:

1. Query the SDSS CAS for SEGUE/SSPP stellar parameters
   (Teff, [Fe/H], log g, radial velocity).
2. Download BOSS spectra in parallel using a thread pool.
3. Run the full preprocessing pipeline on each spectrum.
4. Return arrays ready for TensorFlow training.

Usage::

    from src.sdss_loader import SDSSLoader

    loader = SDSSLoader()
    spectra, labels = loader.build_dataset(n_stars=500, cache_dir='data/raw')
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import cast

import numpy as np
import pandas as pd
from astropy.io.fits import BinTableHDU, HDUList
from astropy.table import Table
from astroquery.sdss import SDSS
from numpy.lib.npyio import NpzFile

from src.preprocessing import SDSS_WAVE_GRID, preprocess_spectrum

logger = logging.getLogger(__name__)

# Joins SpecObj with sppParams (SSPP stellar parameters).
# DR17 exposes the adopted SSPP values via teffadop/fehadop/loggadop;
# we alias them back to the shorter names used elsewhere in the code.
# NEWID() produces a random ordering so repeated calls return different subsets.
_SSPP_QUERY_TEMPLATE = """
SELECT TOP {n_stars}
    sp.plate AS plate,
    sp.mjd AS mjd,
    sp.fiberID AS fiberID,
    pp.teffadop AS Teff,
    pp.fehadop AS feh,
    pp.loggadop AS logg,
    pp.elodiervFinal AS elodiervFinal,
    sp.snMedian AS snMedian
FROM SpecObj AS sp
JOIN sppParams AS pp
    ON sp.specobjid = pp.specobjid
WHERE
    pp.teffadop BETWEEN 4000 AND 10000
    AND pp.fehadop BETWEEN -4.0  AND  1.0
    AND pp.loggadop BETWEEN 0.0   AND  5.5
    AND pp.elodiervFinal IS NOT NULL
    AND pp.elodiervFinal <> {missing_velocity}
    AND sp.snMedian >= {min_snr}
    AND sp.zWarning = 0
ORDER BY NEWID()
""".strip()

_MISSING_VELOCITY = -9999
_LABEL_COLUMNS = {
    "temperature": "Teff",
    "composition": "feh",
    "radial_velocity": "elodiervFinal",
}
_OBSERVATION_COLUMNS = ("plate", "mjd", "fiberID")


class SDSSLoader:
    """Download and preprocess SDSS stellar spectra.

    Args:
        wave_grid:   Target wavelength grid (Å).  Defaults to
                     :data:`~src.preprocessing.SDSS_WAVE_GRID`.
        max_workers: Thread-pool size for parallel spectrum downloads.
    """

    def __init__(
        self,
        wave_grid: np.ndarray | None = None,
        max_workers: int = 8,
    ):
        self.wave_grid: np.ndarray = wave_grid if wave_grid is not None else SDSS_WAVE_GRID
        self.max_workers: int = max_workers

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def query_sspp_stars(
        self,
        n_stars: int = 1000,
        min_snr: float = 10.0,
    ) -> pd.DataFrame:
        """Query the SDSS CAS for SEGUE stars with SSPP stellar parameters.

        Args:
            n_stars: Maximum number of stars to retrieve.
            min_snr: Minimum median S/N per pixel.

        Returns:
            DataFrame with columns ``plate``, ``mjd``, ``fiberID``, ``Teff``,
            ``feh``, ``logg``, ``elodiervFinal``, ``snMedian``.
            In SDSS DR17 these values come from the adopted SSPP columns
            ``teffadop``, ``fehadop``, and ``loggadop`` in ``sppParams``.
            Empty DataFrame when the CAS returns no results.
        """
        sql = _SSPP_QUERY_TEMPLATE.format(
            n_stars=n_stars, min_snr=min_snr, missing_velocity=_MISSING_VELOCITY
        )
        logger.info(
            "Querying SDSS CAS for %d SSPP stars (S/N ≥ %.1f)…", n_stars, min_snr
        )

        # Astroquery generates the synchronous query_sql method at runtime.
        result: Table | None = SDSS.query_sql(sql, data_release=17, cache=False)  # pyright: ignore[reportAttributeAccessIssue]

        if not isinstance(result, Table) or len(result) == 0:
            logger.warning("SDSS query returned no results.")
            return pd.DataFrame()

        df: pd.DataFrame = result.to_pandas()
        velocity = df["elodiervFinal"].to_numpy(dtype=float, na_value=np.nan)
        valid_velocity = np.isfinite(velocity) & (velocity != _MISSING_VELOCITY)
        df = df.loc[(df["snMedian"] >= min_snr) & valid_velocity].reset_index(drop=True)
        logger.info("Retrieved %d stars after S/N and velocity filters.", len(df))
        return df

    def get_spectrum_from_fits(
        self,
        plate: int,
        mjd: int,
        fiberid: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fetch a single SDSS spectrum and return (wavelength, flux, ivar).

        Args:
            plate:   SDSS plate number.
            mjd:     Modified Julian Date of the observation.
            fiberid: Fiber identifier (1-based).

        Returns:
            Tuple of float32 arrays ``(wavelength_Å, flux, ivar)``.

        Raises:
            ValueError: When astroquery returns no spectra for this triplet.
        """
        response = SDSS.get_spectra(plate=plate, mjd=mjd, fiberID=fiberid, data_release=17)

        if not isinstance(response, list) or not response:
            raise ValueError(
                f"No spectrum found for plate={plate}, mjd={mjd}, fiberID={fiberid}"
            )

        speclist = cast(list[HDUList], response)
        try:
            extension = speclist[0][1]
            if not isinstance(extension, BinTableHDU) or extension.data is None:
                raise ValueError("Expected a spectrum table in FITS extension 1.")
            data = extension.data
            # FITS stores log₁₀(wavelength / Å).
            wavelength = (10.0 ** np.asarray(data["loglam"], dtype=np.float64)).astype(np.float32)
            flux = np.array(data["flux"], dtype=np.float32)
            ivar = np.array(data["ivar"], dtype=np.float32)
            return wavelength, flux, ivar
        finally:
            for spectrum in speclist:
                spectrum.close()

    def build_dataset(
        self,
        n_stars: int = 1000,
        min_snr: float = 10.0,
        cache_dir: str = "data/raw",
        *,
        snapshot_path: str | Path | None = None,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Orchestrate the full pipeline: query → parallel download → preprocess.

        Spectra are downloaded in parallel using :attr:`max_workers` threads.
        Rows that fail to download are logged and skipped.

        Args:
            n_stars:   Target number of spectra.
            min_snr:   Minimum median S/N forwarded to :meth:`query_sspp_stars`.
            cache_dir: Directory created for compatibility with existing callers.
                       Astroquery manages its own download cache.
            snapshot_path: Optional path to save the dataset as a NumPy archive.
                           An empty result raises ValueError when saving.

        Returns:
            Tuple ``(spectra, labels)`` where *spectra* is float32
            ``(n_loaded, n_wavelengths)`` and *labels* is a dict with keys
            ``'temperature'``, ``'composition'``, ``'radial_velocity'``.
        """
        Path(cache_dir).mkdir(parents=True, exist_ok=True)

        catalog = self.query_sspp_stars(n_stars=n_stars, min_snr=min_snr)
        rows = cast(list[dict[str, float]], catalog.to_dict(orient="records"))

        def _fetch_and_preprocess(row: dict[str, float]) -> np.ndarray:
            wavelength, flux, ivar = self.get_spectrum_from_fits(
                plate=int(row["plate"]),
                mjd=int(row["mjd"]),
                fiberid=int(row["fiberID"]),
            )
            return preprocess_spectrum(
                wavelength, flux, ivar, target_grid=self.wave_grid
            )

        results: list[tuple[np.ndarray, dict[str, float]]] = []
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {
                pool.submit(_fetch_and_preprocess, row): row
                for row in rows
            }
            for future in as_completed(futures):
                row = futures[future]
                try:
                    results.append((future.result(), row))
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Skipping plate=%s mjd=%s fiberID=%s — %s",
                        row["plate"],
                        row["mjd"],
                        row["fiberID"],
                        exc,
                    )

        if not results:
            if snapshot_path is not None:
                raise ValueError("No usable SDSS spectra to save.")
            return np.empty((0, len(self.wave_grid)), dtype=np.float32), {
                name: np.empty(0, dtype=np.float64) for name in _LABEL_COLUMNS
            }

        spectra = np.stack([spectrum for spectrum, _ in results], axis=0)
        loaded_rows = [row for _, row in results]
        labels = {
            name: np.array([row[column] for row in loaded_rows], dtype=np.float64)
            for name, column in _LABEL_COLUMNS.items()
        }

        if snapshot_path is not None:
            path = Path(snapshot_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            observations = {
                column: np.array([row[column] for row in loaded_rows], dtype=np.int64)
                for column in _OBSERVATION_COLUMNS
            }
            with NamedTemporaryFile(dir=path.parent, delete=False) as temporary_file:
                temporary_path = Path(temporary_file.name)
                try:
                    np.savez_compressed(
                        temporary_file,
                        spectra=spectra,
                        wavelength=self.wave_grid,
                        temperature=labels["temperature"],
                        composition=labels["composition"],
                        radial_velocity=labels["radial_velocity"],
                        plate=observations["plate"],
                        mjd=observations["mjd"],
                        fiberID=observations["fiberID"],
                    )
                    temporary_file.close()
                    _ = temporary_path.replace(path)
                finally:
                    temporary_path.unlink(missing_ok=True)

        logger.info(
            "Dataset built: %d spectra × %d bins.", spectra.shape[0], spectra.shape[1]
        )
        return spectra, labels


def load_sdss_snapshot(path: str | Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Read model inputs and labels from a saved SDSS archive without network access."""
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, NpzFile):
        raise ValueError("Expected a labeled SDSS .npz dataset.")
    with archive:
        return archive["spectra"], {name: archive[name] for name in _LABEL_COLUMNS}


def load_sdss_spectra(
    cache_dir: str = "data/raw",
    n_stars: int = 1000,
    min_snr: float = 10.0,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Load SDSS spectra and SSPP labels ready for training.

    Args:
        cache_dir: Directory created for compatibility with existing callers.
        n_stars:   Number of spectra to download.
        min_snr:   Minimum median S/N per pixel.

    Returns:
        ``(spectra, labels)`` — see :meth:`SDSSLoader.build_dataset`.
    """
    return SDSSLoader().build_dataset(
        n_stars=n_stars, min_snr=min_snr, cache_dir=cache_dir
    )
