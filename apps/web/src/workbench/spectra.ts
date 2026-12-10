export interface Observation {
  id: string;
  plate: number;
  mjd: number;
  fiber_id: number;
}

export interface Predictions {
  temperature_k: number;
  metallicity_dex: number;
  radial_velocity_km_s: number;
}

export interface Sample {
  wavelength: number;
  flux: number;
}

export interface Spectrum extends Observation {
  samples: Sample[];
  predictions: Predictions | null;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function isNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

function isObservation(value: unknown): value is Observation {
  return isRecord(value) &&
    typeof value.id === 'string' && value.id.length > 0 &&
    Number.isInteger(value.plate) && Number.isInteger(value.mjd) && Number.isInteger(value.fiber_id);
}

function isPredictions(value: unknown): value is Predictions {
  return isRecord(value) &&
    isNumber(value.temperature_k) && isNumber(value.metallicity_dex) && isNumber(value.radial_velocity_km_s);
}

async function getJson(base: string, path: string, signal?: AbortSignal): Promise<unknown> {
  const timeout = AbortSignal.timeout(12_000);
  const response = await fetch(base.replace(/\/+$/, '') + path, {
    headers: { Accept: 'application/json' },
    signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
  });
  if (!response.ok) throw new Error(`Spectra API returned HTTP ${response.status}`);
  return response.json();
}

export async function listObservations(base: string, limit: number, offset: number): Promise<Observation[]> {
  const data = await getJson(base, `/spectra?limit=${limit}&offset=${offset}`);
  if (!isRecord(data) || !Array.isArray(data.observations) || !data.observations.every(isObservation)) {
    throw new Error('Invalid observation list');
  }
  return data.observations;
}

export function decodeSpectrum(data: unknown, id: string): Spectrum {
  if (!isRecord(data) || !isObservation(data) || data.id !== id) {
    throw new Error('Invalid observation identity');
  }

  const { plate, mjd, fiber_id, wavelength_angstrom, normalized_flux, predictions } = data;
  if (
    !Array.isArray(wavelength_angstrom) || !wavelength_angstrom.every(isNumber) ||
    !Array.isArray(normalized_flux) || !normalized_flux.every(isNumber) ||
    wavelength_angstrom.length !== normalized_flux.length ||
    (predictions !== null && !isPredictions(predictions))
  ) {
    throw new Error('Invalid spectrum data');
  }

  const samples = wavelength_angstrom
    .map((wavelength, index) => ({ wavelength, flux: normalized_flux[index] }))
    .sort((a, b) => a.wavelength - b.wavelength);
  return { id, plate, mjd, fiber_id, samples, predictions };
}

export async function getSpectrum(base: string, id: string, signal: AbortSignal): Promise<Spectrum> {
  return decodeSpectrum(await getJson(base, `/spectra/${encodeURIComponent(id)}`, signal), id);
}
