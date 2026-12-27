// SPDX-License-Identifier: MIT
// The picture of a KV cache with two layers: for each layer a table with a row for each word, and in it a
// place for the key and one for the value. Under each column stands the thread that stores there. `map` has
// `layers`, as {words}, the number of words that the cache has room for. A place in the lesson can hold:
//   kept   how many words the cache holds from this place on (0)
//   fresh  the number of the word whose key and value the threads store here
//   used   the bytes that are counted so far (0)
//   counts true when the threads add to that count here
//   busy   true when the threads run here
export function layersPicture({layers: {words}}, {kept = 0, fresh, used = 0, counts, busy} = {}, label = '') {
  const cell = 45, high = 26, foot = 76 + words * high, hot = busy ? ' is-hot' : '';
  const box = (x, y, value, mark) => `<g class="cell${mark ? ' is-new' : ''}"><rect x="${x}" y="${y}" width="${cell}" height="${high}"/><text x="${x + cell / 2}" y="${y + 18}">${value}</text></g>`;
  const panel = k => {
    const left = 8 + 155 * k, first = left + 54;
    return `<rect class="memory" x="${left}" y="28" width="149" height="${foot - 20}" rx="8"/><text class="t" x="${left + 8}" y="46">Layer ${k}</text>${['key', 'value'].map((name, i) => `<text class="s" x="${first + cell * (i + .5)}" y="66" text-anchor="middle">${name}</text>`).join('')}${
      Array.from({length: words}, (_, n) => `<text class="s" x="${left + 6}" y="${90 + n * high}">word ${n}</text>${[0, 1].map(i => box(first + cell * i, 72 + n * high, n < kept ? 1 : 0, n === fresh)).join('')}`).join('')}<rect class="chip" x="${left - 7 + 6 * k}" y="${foot + 56}" width="${157 - k}" height="42" rx="12"/><text class="s" x="${left + 4}" y="${foot + 81}">block ${k}</text><g class="is-on${hot}">${
      [0, 1].map(i => `<g class="thread"><circle cx="${first + cell * (i + .5)}" cy="${foot + 77}" r="14"/><text class="number" x="${first + cell * (i + .5)}" y="${foot + 82}">${i}</text></g>`).join('')}</g>`;
  };
  return `<svg class="gpu-map${label ? '' : ' layers-map'}" viewBox="0 0 320 ${foot + 100}" role="img" ${label ? `aria-label="${label}"` : 'aria-labelledby="map-title map-say"'}>${label ? '' : '<title id="map-title">The KV cache in the GPU’s memory, a table for each layer, and below it the two blocks with their threads</title>'}<rect class="chip" x="1" y="1" width="318" height="${foot + 46}" rx="12"/><text class="s" x="11" y="20">GPU memory</text>${panel(0)}${panel(1)}<text class="c" x="140" y="${foot + 32}" text-anchor="end">used</text>${box(148, foot + 14, used, counts)}<text class="s" x="200" y="${foot + 32}">bytes</text></svg>`;
}
// Draws the picture in a box, and gives the function that shows a place of the lesson.
export function drawLayers(box, map) {
  return place => { box.innerHTML = layersPicture(map, place); };
}
