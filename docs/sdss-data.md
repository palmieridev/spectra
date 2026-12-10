# SDSS data fetch and preprocessing

This project fetches **optical stellar spectra** plus a small set of stellar-parameter labels from the Sloan Digital Sky Survey (SDSS).

The [loader](../packages/ml/src/sdss_loader.py) does two separate jobs:

1. **query catalog metadata** from SDSS CAS tables, and
2. **download spectra** from SDSS FITS products using the returned identifiers.

## What we query from CAS

The SQL query joins:

- `SpecObj` — one row per spectrum / spectroscopic observation
- `sppParams` — SSPP-derived stellar parameter estimates for SEGUE stars

Join key:

- `sp.specobjid = pp.specobjid`

### Fields we keep

| Output column | Source table | Source column | Meaning | Used for |
| --- | --- | --- | --- | --- |
| `plate` | `SpecObj` | `plate` | Plate identifier for the observation | spectrum retrieval |
| `mjd` | `SpecObj` | `mjd` | Modified Julian Date of the observation | spectrum retrieval |
| `fiberID` | `SpecObj` | `fiberID` | Fiber position on the plate | spectrum retrieval |
| `Teff` | `sppParams` | `teffadop` | Adopted effective temperature in K | training label |
| `feh` | `sppParams` | `fehadop` | Adopted metallicity proxy `[Fe/H]` in dex | training label |
| `logg` | `sppParams` | `loggadop` | Adopted surface gravity in dex | quality / astrophysical filtering |
| `elodiervFinal` | `sppParams` | `elodiervfinal` | Final radial velocity estimate in km/s | training label |
| `snMedian` | `SpecObj` | `snMedian` | Median signal-to-noise per pixel | quality filtering |

## Why the adopted SSPP columns matter

SDSS DR17 exposes the SSPP parameters under **adopted** column names such as:

- `teffadop`
- `fehadop`
- `loggadop`

Those are aliased in the SQL query back to the shorter names already used in the Python code:

- `Teff`
- `feh`
- `logg`

That keeps the downstream code stable while matching the actual DR17 schema.

## Query constraints

The fetch is intentionally restricted to reasonable stellar spectra:

- `teffadop BETWEEN 4000 AND 10000`
- `fehadop BETWEEN -4.0 AND 1.0`
- `loggadop BETWEEN 0.0 AND 5.5`
- `elodiervFinal IS NOT NULL` and `elodiervFinal <> -9999`
- `snMedian >= min_snr`
- `zWarning = 0`

These cuts aim to:

- avoid obviously bad or low-information spectra,
- keep labels in a plausible stellar range,
- exclude spectra with SDSS redshift / pipeline warning flags,
- reduce the number of failed downloads and unusable samples.

SDSS uses `-9999` for a missing ELODIE radial velocity. The loader excludes those
rows before downloading spectra and also checks that the returned velocities are finite.
All three labels are required by the current model.

## What we fetch after the SQL query

For every retained row, the loader calls:

- `SDSS.get_spectra(plate=..., mjd=..., fiberID=...)`

The returned FITS data contains at least these arrays in the binary table extension:

| FITS field | Meaning | How we use it |
| --- | --- | --- |
| `loglam` | `log10(wavelength / Å)` | converted to linear wavelength in Å |
| `flux` | observed flux per pixel | model input after preprocessing |
| `ivar` | inverse variance | bad-pixel masking / interpolation |

## Preprocessing pipeline

Each spectrum goes through:

1. **bad-pixel masking** using `ivar <= 0` and non-finite flux checks,
2. **interpolation** onto a shared SDSS wavelength grid,
3. **continuum normalization** using a running median.

The common grid is defined in [preprocessing.py](../packages/ml/src/preprocessing.py):

- wavelength range: about **3800 Å to 9200 Å**
- bins: **3748**
- spacing: log-spaced

## What the model finally sees

### Input

A 2D array of spectra:

- shape: `(n_loaded, 3748)`
- dtype: `float32`
- values: continuum-normalized flux

### Labels

A dictionary with three regression targets:

- `temperature` ← `Teff`
- `composition` ← `feh`
- `radial_velocity` ← `elodiervFinal`

Note that `logg` is currently used as a **selection / filtering field**, not as an output head.

## End-to-end data flow

```mermaid
flowchart TD
    A[build_dataset\nrequest n_stars and min_snr] --> B[SQL query against SDSS CAS]
    B --> C[Join SpecObj with sppParams]
    C --> D[Return plate / mjd / fiberID\nplus adopted stellar labels]
    D --> E[Parallel SDSS.get_spectra calls]
    E --> F[FITS binary table\nloglam, flux, ivar]
    F --> G[mask_bad_pixels]
    G --> H[interpolate_to_grid]
    H --> I[normalize_continuum]
    I --> J[stack spectra into float32 array]
    D --> K[extract labels\nTeff, feh, elodiervFinal]
    J --> L[training-ready dataset]
    K --> L
```

## Catalog relationship diagram

```mermaid
erDiagram
    SPECOBJ ||--|| SPPPARAMS : "joined by specobjid"

    SPECOBJ {
        bigint specobjid
        int plate
        int mjd
        int fiberID
        float snMedian
        int zWarning
    }

    SPPPARAMS {
        bigint specobjid
        float teffadop
        float fehadop
        float loggadop
        float elodiervfinal
    }
```

## Sample lifecycle for one row

```mermaid
sequenceDiagram
    participant Loader as SDSSLoader
    participant CAS as SDSS CAS
    participant Archive as SDSS Spectrum Archive
    participant Prep as Preprocessing

    Loader->>CAS: SQL query for star metadata
    CAS-->>Loader: plate, mjd, fiberID, Teff, feh, logg, elodiervFinal, snMedian
    Loader->>Archive: get_spectra(plate, mjd, fiberID)
    Archive-->>Loader: FITS HDUList with loglam, flux, ivar
    Loader->>Prep: preprocess_spectrum(wavelength, flux, ivar)
    Prep-->>Loader: normalized spectrum on shared grid
    Loader-->>Loader: attach temperature / composition / radial_velocity labels
```

## Practical notes

- The SQL uses `ORDER BY NEWID()` so fresh downloads can sample different observations.
- Some catalog rows can still fail during spectrum download; those rows are logged and skipped.
- The final number of saved spectra can therefore be lower than the requested `n_stars`.
- Astroquery manages its own FITS download cache. The loader's legacy `cache_dir` argument only creates the directory.

## Save a dataset and reuse it for training

```bash
make fetch-sdss
make train-sdss
```

`make fetch-sdss` requests up to 2,000 observations with median S/N of at least 15
and saves `data/processed/sdss.npz`. Use `SDSS_STARS`, `SDSS_MIN_SNR`, and
`SDSS_DATASET` to change the sample size, S/N threshold, or output path.

The archive stores `spectra`, the shared `wavelength` grid in Å, the three label
arrays, and `plate`, `mjd`, and `fiberID`. The labels and observation IDs at index
`i` belong to `spectra[i]`.

`make train-sdss` fetches the archive if it is missing and reuses it on subsequent
runs. Pass the same `SDSS_DATASET` to both commands when working with a custom
path. Reusing the archive and the fixed split seed gives you the same training
and validation examples across runs. Run `make fetch-sdss` again to replace it
with a fresh sample. A fetch with zero usable spectra leaves an existing archive intact.
