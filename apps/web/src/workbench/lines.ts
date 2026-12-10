export const lineAtlas = [
  { id: 'ca-k', name: 'Ca II K', marker: 'Ca K', symbol: 'K', rest: 3934.78, species: 'Ionized calcium', diagnostic: 'Metal-line strength' },
  { id: 'h-delta', name: 'Hδ', symbol: 'δ', rest: 4102.89, species: 'Hydrogen', diagnostic: 'Balmer absorption' },
  { id: 'h-gamma', name: 'Hγ', symbol: 'γ', rest: 4341.68, species: 'Hydrogen', diagnostic: 'Balmer absorption' },
  { id: 'h-beta', name: 'Hβ', marker: 'Hβ', symbol: 'β', rest: 4862.68, species: 'Hydrogen', diagnostic: 'Balmer absorption' },
  { id: 'h-alpha', name: 'Hα', marker: 'Hα', symbol: 'α', rest: 6564.61, species: 'Hydrogen', diagnostic: 'Balmer absorption' },
  { id: 'ca-triplet', name: 'Ca II triplet¹', marker: 'Ca II', symbol: 'Ca', rest: 8544.44, species: 'Ionized calcium', diagnostic: 'Metal-line strength' },
] as const;

export type ReferenceLine = typeof lineAtlas[number];
export const defaultLine = lineAtlas[4];

// These two overview markers refer to representative transitions in each blend.
export const overviewMarkers = [
  ...lineAtlas.flatMap((line) => 'marker' in line ? [{ rest: line.rest, label: line.marker }] : []),
  { rest: 5174.13, label: 'Mg b' },
  { rest: 5891.58, label: 'Na D' },
];

export const lineWindow = 50;

export function dopplerShift(rest: number, velocity: number): number | null {
  const beta = velocity / 299_792.458;
  return Math.abs(beta) < 1 ? rest * Math.expm1(Math.atanh(beta)) : null;
}
