import type { Sample } from './spectra';

interface Marker {
  rest: number;
  label: string;
}

export type Range = readonly [number, number];

export function sampleRange(samples: Sample[]): Range | undefined {
  const first = samples.at(0);
  const last = samples.at(-1);
  if (!first || !last) return;
  return first.wavelength === last.wavelength
    ? [first.wavelength - 1, last.wavelength + 1]
    : [first.wavelength, last.wavelength];
}

function ticks(min: number, max: number, count: number): number[] {
  const roughStep = (max - min) / count;
  const magnitude = 10 ** Math.floor(Math.log10(roughStep));
  const step = ([1, 2, 2.5, 5, 10].find((factor) => factor * magnitude >= roughStep) ?? 10) * magnitude;
  const first = Math.ceil(min / step);
  const last = Math.floor(max / step);
  return Array.from({ length: last - first + 1 }, (_, index) => (first + index) * step);
}

export function drawPlot(canvas: HTMLCanvasElement, samples: Sample[], range: Range, markers: Marker[]) {
  const { width, height } = canvas.getBoundingClientRect();
  const context = canvas.getContext('2d');
  if (!width || !height || !context) return;

  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  context.scale(scale, scale);

  const [minWavelength, maxWavelength] = range;
  let minFlux = 0.5;
  let maxFlux = 1.12;
  for (const { flux } of samples) {
    minFlux = Math.min(minFlux, flux);
    maxFlux = Math.max(maxFlux, flux);
  }
  const top = 31;
  const bottom = height - 53;
  const left = width < 420 ? 35 : 39;
  const right = width - 9;
  const x = (wavelength: number) => left + ((wavelength - minWavelength) / (maxWavelength - minWavelength)) * (right - left);
  const y = (flux: number) => bottom - (flux / (maxFlux - minFlux) - minFlux / (maxFlux - minFlux)) * (bottom - top);

  context.fillStyle = '#0b161e';
  context.fillRect(left, top, right - left, bottom - top);
  const font = getComputedStyle(canvas).getPropertyValue('--mono');
  context.font = `11px ${font}`;
  context.textBaseline = 'middle';

  context.textAlign = 'right';
  for (const flux of ticks(minFlux, maxFlux, 6)) {
    const row = y(flux);
    context.fillStyle = '#253542';
    context.fillRect(left, row, right - left, 1);
    context.fillStyle = '#a4b6c3';
    context.fillText(flux.toLocaleString('en-US', { notation: 'compact', maximumFractionDigits: 2 }), left - 7, row);
  }

  context.textAlign = 'center';
  for (const wavelength of ticks(minWavelength, maxWavelength, width < 450 ? 4 : 6)) {
    const column = x(wavelength);
    context.fillStyle = '#20313b';
    context.fillRect(column, top, 1, bottom - top);
    context.fillStyle = '#a4b6c3';
    context.fillText(String(Number(wavelength.toPrecision(8))), Math.min(column, width - 16), bottom + 14);
  }
  context.fillText('Observed vacuum wavelength (Å)', (left + right) / 2, height - 15);

  const trace = new Path2D();
  for (const [index, sample] of samples.entries()) {
    const px = x(sample.wavelength);
    const py = y(sample.flux);
    if (index === 0) trace.moveTo(px, py);
    else trace.lineTo(px, py);
  }
  if (samples.length > 1) {
    const area = new Path2D(trace);
    area.lineTo(x(samples[samples.length - 1].wavelength), bottom);
    area.lineTo(x(samples[0].wavelength), bottom);
    area.closePath();
    const gradient = context.createLinearGradient(0, top, 0, bottom);
    gradient.addColorStop(0, '#55cbb256');
    gradient.addColorStop(1, '#55cbb203');
    context.fillStyle = gradient;
    context.fill(area);
  }

  let previousLabelEnd = 0;
  for (const marker of [...markers].sort((a, b) => a.rest - b.rest)) {
    if (marker.rest < minWavelength || marker.rest > maxWavelength) continue;
    const column = x(marker.rest);
    context.strokeStyle = '#dfa66a';
    context.setLineDash([3, 4]);
    context.beginPath();
    context.moveTo(column, top - 8);
    context.lineTo(column, bottom);
    context.stroke();

    const labelWidth = context.measureText(marker.label).width;
    const labelX = Math.min(Math.max(column, labelWidth / 2), width - labelWidth / 2);
    if (labelX - labelWidth / 2 > previousLabelEnd) {
      context.fillStyle = '#f6be7f';
      context.fillText(marker.label, labelX, top - 17);
      previousLabelEnd = labelX + labelWidth / 2 + 7;
    }
  }
  context.setLineDash([]);
  context.strokeStyle = '#79e7cf';
  context.lineWidth = 1.1;
  context.stroke(trace);
  if (samples.length === 1) {
    context.beginPath();
    context.arc(x(samples[0].wavelength), y(samples[0].flux), 2.5, 0, Math.PI * 2);
    context.fillStyle = '#79e7cf';
    context.fill();
  }
}
