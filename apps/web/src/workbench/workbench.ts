import { PUBLIC_SPECTRA_API_URL, PUBLIC_SPECTRA_FIXTURE } from 'astro:env/client';
import { defaultLine, dopplerShift, lineAtlas, lineWindow, overviewMarkers } from './lines';
import type { ReferenceLine } from './lines';
import { drawPlot, sampleRange } from './plot';
import type { Range } from './plot';
import { getSpectrum, listObservations } from './spectra';
import type { Observation, Spectrum } from './spectra';

const byId = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const write = (id: string, value: string) => { byId(id).textContent = value; };
const format = (value: number, fraction = 0, signed = false) => value.toLocaleString('en-US', {
  minimumFractionDigits: fraction,
  maximumFractionDigits: fraction,
  signDisplay: signed ? 'exceptZero' : 'auto',
}).replace('-', '−');
const predictionSource = PUBLIC_SPECTRA_FIXTURE ? 'fixture' : 'model';

const catalog = byId<HTMLUListElement>('observations');
const tabs = [byId<HTMLButtonElement>('overview-tab'), byId<HTMLButtonElement>('inspector-tab')];
const panels = [byId('overview-panel'), byId('inspector-panel')];
const detailState = byId('detail-state');
const retryDetail = byId<HTMLButtonElement>('retry-detail');
const retryCatalog = byId<HTMLButtonElement>('retry-catalog');
const pagination = byId('catalog-pagination');
const previousPage = byId<HTMLButtonElement>('previous-page');
const nextPage = byId<HTMLButtonElement>('next-page');
const pageSize = 8;
const lineButtons = [...document.querySelectorAll<HTMLButtonElement>('[data-line]')];
const overviewCanvas = byId<HTMLCanvasElement>('overview-plot');
const profileCanvas = byId<HTMLCanvasElement>('profile-plot');

let selection: Observation | undefined;
let spectrum: Spectrum | undefined;
let activeTab = 0;
let activeLine: ReferenceLine = defaultLine;
let detailRequest: AbortController | undefined;
let pageOffset = 0;

function showDetailState(message: string, retry = false) {
  spectrum = undefined;
  write('detail-status', message);
  retryDetail.hidden = !retry;
  updatePanels();
}

function updatePanels() {
  detailState.hidden = !!spectrum;
  for (const [index, tab] of tabs.entries()) {
    tab.setAttribute('aria-selected', String(index === activeTab));
    tab.tabIndex = index === activeTab ? 0 : -1;
    panels[index].hidden = !spectrum || index !== activeTab;
  }
  renderPlot();
}

function selectTab(tab: number, focus = false) {
  activeTab = tab;
  updatePanels();
  if (focus) tabs[tab].focus();
}

for (const [index, tab] of tabs.entries()) {
  tab.addEventListener('click', () => selectTab(index));
  tab.addEventListener('keydown', (event) => {
    switch (event.key) {
      case 'ArrowLeft':
      case 'ArrowRight':
        selectTab(1 - index, true);
        break;
      case 'Home':
        selectTab(0, true);
        break;
      case 'End':
        selectTab(tabs.length - 1, true);
        break;
      default:
        return;
    }
    event.preventDefault();
  });
}

function renderPlot() {
  if (!spectrum) return;
  const profile = activeTab === 1;
  const canvas = profile ? profileCanvas : overviewCanvas;
  const message = byId(profile ? 'profile-message' : 'overview-message');
  const range: Range | undefined = profile
    ? [activeLine.rest - lineWindow / 2, activeLine.rest + lineWindow / 2]
    : sampleRange(spectrum.samples);
  const samples = profile && range
    ? spectrum.samples.filter(({ wavelength }) => wavelength >= range[0] && wavelength <= range[1])
    : spectrum.samples;

  canvas.hidden = !samples.length;
  message.hidden = !!samples.length;
  if (!samples.length || !range) {
    message.textContent = profile
      ? 'No observed samples in this wavelength window.'
      : 'No flux samples are available for this observation.';
    return;
  }

  const markers = profile ? [{ rest: activeLine.rest, label: `Rest ${activeLine.name}` }] : overviewMarkers;
  const label = profile ? `${activeLine.name} line profile` : 'Optical spectrum';
  canvas.setAttribute('aria-label', `${label}. ${samples.length} continuum-normalized flux samples from ${format(range[0], 2)} to ${format(range[1], 2)} angstroms in observed vacuum wavelengths.`);
  drawPlot(canvas, samples, range, markers);
}

const resize = new ResizeObserver(renderPlot);
for (const canvas of [overviewCanvas, profileCanvas]) {
  if (canvas.parentElement) resize.observe(canvas.parentElement);
}

function renderLine() {
  for (const button of lineButtons) {
    button.setAttribute('aria-pressed', String(button.dataset.line === activeLine.id));
  }
  for (const row of document.querySelectorAll<HTMLElement>('[data-feature]')) {
    row.classList.toggle('selected', row.dataset.feature === activeLine.id);
  }

  const velocity = spectrum?.predictions?.radial_velocity_km_s;
  const shift = velocity === undefined ? null : dopplerShift(activeLine.rest, velocity);

  write('profile-title', `${activeLine.name} line profile`);
  write('profile-badge', activeLine.species);
  write('rest-wavelength', `${format(activeLine.rest, 2)} Å`);
  write('shifted-wavelength', shift === null ? '—' : `${format(activeLine.rest + shift, 2)} Å`);
  write('wavelength-shift', shift === null ? '—' : `${format(shift, 2, true)} Å`);
  write('doppler-description', velocity === undefined
    ? 'Model radial velocity unavailable'
    : shift === null
      ? 'Model radial velocity is outside the physical range'
      : `At the ${predictionSource} radial velocity of ${format(velocity, 1, true)} km/s`);
}

function selectLine(id: string | undefined) {
  const line = lineAtlas.find((entry) => entry.id === id);
  if (!line) return;
  activeLine = line;
  renderLine();
  renderPlot();
}

for (const button of lineButtons) {
  button.addEventListener('click', () => selectLine(button.dataset.line));
}

byId('inspect-lines').addEventListener('click', () => selectTab(1, true));
for (const button of document.querySelectorAll<HTMLButtonElement>('[data-inspect]')) {
  button.addEventListener('click', () => {
    selectLine(button.dataset.inspect);
    selectTab(1, true);
  });
}

function renderOverview(data: Spectrum) {
  const predictions = data.predictions;
  byId('prediction-values').hidden = !predictions;
  byId('no-predictions').hidden = !!predictions;
  byId('prediction-badge').classList.toggle('green', !!predictions);
  const predictionLabel = PUBLIC_SPECTRA_FIXTURE ? 'Fixture output' : 'Model output';
  write('prediction-badge', predictions ? predictionLabel : 'Unavailable');

  if (predictions) {
    write('temperature', format(predictions.temperature_k));
    write('metallicity', format(predictions.metallicity_dex, 2));
    write('velocity', format(predictions.radial_velocity_km_s, 1, true));
  }

  const first = data.samples.at(0)?.wavelength;
  const last = data.samples.at(-1)?.wavelength;
  const range = first === undefined || last === undefined ? 'Unavailable' : `${format(first)}–${format(last)} Å`;
  write('wavelength-range', range);
}

async function selectObservation(observation: Observation) {
  selection = observation;
  detailRequest?.abort();
  const request = new AbortController();
  detailRequest = request;

  for (const button of catalog.querySelectorAll<HTMLButtonElement>('button')) {
    button.setAttribute('aria-pressed', String(button.dataset.observation === observation.id));
  }
  write('observation-title', observation.id);
  write('observation-meta', `Plate ${observation.plate} / MJD ${observation.mjd} / Fiber ${observation.fiber_id}`);
  showDetailState('Loading spectrum…');

  try {
    const data = await getSpectrum(PUBLIC_SPECTRA_API_URL, observation.id, request.signal);
    if (request.signal.aborted) return;
    spectrum = data;
    renderOverview(data);
    renderLine();
    updatePanels();
  } catch {
    if (!request.signal.aborted) showDetailState('Could not load this spectrum from the Spectra API.', true);
  }
}

async function loadCatalog(offset = 0) {
  pageOffset = offset;
  detailRequest?.abort();
  selection = undefined;
  catalog.replaceChildren();
  previousPage.disabled = true;
  nextPage.disabled = true;
  retryCatalog.hidden = true;
  write('page-range', '…');
  write('observation-title', 'SDSS spectrum');
  write('observation-meta', 'SDSS optical spectra / Continuum normalized');
  write('catalog-status', 'Loading observations…');
  showDetailState('Loading observations…');
  try {
    const observations = await listObservations(PUBLIC_SPECTRA_API_URL, pageSize + 1, offset);
    const page = observations.slice(0, pageSize);
    nextPage.disabled = observations.length <= pageSize;
    pagination.hidden = offset === 0 && nextPage.disabled;
    if (!observations.length) {
      write('catalog-status', 'No observations on this page.');
      write('page-range', '—');
      showDetailState(offset === 0 ? 'No SDSS observations are available.' : 'No SDSS observations on this page.');
      return;
    }
    for (const observation of page) {
      const item = document.createElement('li');
      const button = document.createElement('button');
      const icon = document.createElement('span');
      icon.textContent = '⌁';
      icon.setAttribute('aria-hidden', 'true');
      button.type = 'button';
      button.className = 'observation-button';
      button.dataset.observation = observation.id;
      button.append(icon, observation.id);
      button.addEventListener('click', () => void selectObservation(observation));
      item.append(button);
      catalog.append(item);
    }
    write('page-range', `${format(offset + 1)}–${format(offset + page.length)}`);
    write('catalog-status', '');
    void selectObservation(observations[0]);
  } catch {
    write('page-range', '—');
    pagination.hidden = offset === 0;
    write('catalog-status', 'Could not load observations.');
    retryCatalog.hidden = false;
    showDetailState('Could not load observations from the Spectra API. Use Retry list to try again.');
  } finally {
    previousPage.disabled = offset === 0;
  }
}

retryDetail.addEventListener('click', () => {
  if (selection) void selectObservation(selection);
});
retryCatalog.addEventListener('click', () => void loadCatalog(pageOffset));
previousPage.addEventListener('click', () => void loadCatalog(pageOffset - pageSize));
nextPage.addEventListener('click', () => void loadCatalog(pageOffset + pageSize));
void loadCatalog();
