# SDSS data notes

This directory documents the real Sloan Digital Sky Survey data used by the training pipeline.

## Files

- `sdss-data.md` — query details, field definitions, preprocessing notes, and diagrams.

## Why this exists

The project does not train on synthetic metadata alone. For the SDSS path, it:

1. queries the SDSS Catalog Archive Server (CAS) for stars with SSPP-derived stellar parameters,
2. uses the returned `plate` / `mjd` / `fiberID` triplet to fetch the corresponding FITS spectrum,
3. converts and preprocesses the spectrum onto a common wavelength grid,
4. returns arrays ready for model training.

See [SDSS data fetch and preprocessing](sdss-data.md) for the full breakdown
and the Make commands for saving and reusing a training dataset.
