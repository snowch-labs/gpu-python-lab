// SPDX-License-Identifier: MIT
// A picture of 8 rows of 8 pixels, made of 64 numbers from 0 to 255. Colours of a drawing are
// attributes here: the pages allow no style attributes.
export const pixels = values => `<svg class="pixels" viewBox="0 0 8 8" role="img" aria-label="${values.length ? 'A picture with 8 rows of 8 pixels' : 'No picture yet'}" shape-rendering="crispEdges">${Array.from({length: 64}, (_, i) => {
  const grey = Math.max(0, Math.min(255, Math.trunc(values[i]) || 0));
  return `<path fill="rgb(${grey},${grey},${grey})" d="M${i % 8} ${i >> 3}h1v1h-1z"/>`;
}).join('')}</svg>`;
export const numbersIn = text => (text.match(/-?\d+/g) ?? []).map(Number);
