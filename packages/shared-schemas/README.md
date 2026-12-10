# Shared schemas

Use this directory for language-neutral JSON Schema files that describe data
exchanged between ML exports, the API, and the web app. Add each schema when
its producer and consumer agree on the payload and units.

## SDSS observations

The [SDSS observation schema](sdss-observations.schema.json) defines both
successful response bodies.

- `GET /spectra` returns an `observations` array of identity objects in snapshot
  row order. `limit` defaults to 50 and accepts integers from 1 through 100.
  `offset` defaults to 0 and accepts integers from 0 through 2,147,483,647. It
  counts rows from zero. An offset at or past the end returns an empty array.
  Invalid pagination returns `422`.
- `GET /spectra/{id}` returns the same identity fields plus
  `wavelength_angstrom`, `normalized_flux`, and `predictions`. An unrecognized
  ID returns `404` when the snapshot is available.
- Both routes return `503` with a JSON `detail` string when the SDSS snapshot
  cannot be loaded. The string points to the `SPECTRA_SNAPSHOT` setting.

An identity contains `plate`, `mjd`, and `fiber_id` as integers, with `id` built
as `<plate>-<mjd>-<fiber_id>`. The first real observation, for example, has ID
`2965-54594-255`.

`wavelength_angstrom` is an increasing array of observed vacuum wavelengths in
ångströms. `normalized_flux` is continuum-normalized flux on that grid. The
arrays are equal in length and matching indices describe the same wavelength
bin. The shared SDSS grid has 3,748 bins.

`predictions` is `null` in the read-only explorer. A populated value is reserved
for model-derived effective temperature in kelvin (`temperature_k`), metallicity
`[Fe/H]` in dex (`metallicity_dex`), and radial velocity in km/s
(`radial_velocity_km_s`). The SDSS reference labels are omitted from the payload.
