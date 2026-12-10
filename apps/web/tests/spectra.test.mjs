import assert from 'node:assert/strict';
import test from 'node:test';
import { dopplerShift } from '../src/workbench/lines.ts';
import { decodeSpectrum } from '../src/workbench/spectra.ts';

const id = '2965-54594-255';
const detail = {
  id,
  plate: 2965,
  mjd: 54594,
  fiber_id: 255,
  wavelength_angstrom: [6565, 6564.5],
  normalized_flux: [0.85, 0.64],
  predictions: null,
};

test('keeps flux paired with its wavelength and preserves null predictions', () => {
  const spectrum = decodeSpectrum(detail, id);

  assert.deepEqual(spectrum.samples, [
    { wavelength: 6564.5, flux: 0.64 },
    { wavelength: 6565, flux: 0.85 },
  ]);
  assert.equal(spectrum.predictions, null);
});

test('rejects misaligned samples, missing predictions and stale response IDs', () => {
  assert.throws(() => decodeSpectrum({ ...detail, normalized_flux: [0.85] }, id));
  assert.throws(() => decodeSpectrum({ ...detail, predictions: undefined }, id));
  assert.throws(() => decodeSpectrum(detail, '2965-54594-256'));
});

test('calculates signed vacuum wavelength shifts from km/s', () => {
  assert.equal(dopplerShift(6564.61, 0), 0);
  assert.equal(dopplerShift(6564.61, 24.8).toFixed(2), '0.54');
  assert.equal(dopplerShift(6564.61, -24.8).toFixed(2), '-0.54');
  assert.equal(dopplerShift(6564.61, 299792.458), null);
});
