// SPDX-License-Identifier: MIT
// The picture of a few threads and the arrays that they use, for lessons in which it matters what
// each thread reads, holds and stores. `map` has the `arrays`, as {name, values}, how many
// `threads` run, and `group`, the word for them. A place in the lesson can hold:
//   arrays  the values of an array from this place on, by its name
//   hold    what each thread holds, or '' for nothing
//   waits   the numbers of the threads that wait here
//   reads, stores   the arrows: [thread, name of the array, place]
const WIDTH = 320, CELL = 30, GAP = 24;
const threadAt = (i, threads) => WIDTH * (i + .5) / threads;

function layout(arrays) {
  const cells = arrays.reduce((sum, {values}) => sum + values.length, 0), cell = Math.min(CELL, (WIDTH - 24 - GAP * (arrays.length - 1)) / cells);
  let x = (WIDTH - cell * cells - GAP * (arrays.length - 1)) / 2;
  return Object.fromEntries(arrays.map(({name, values}) => {
    const left = x;
    x += cell * values.length + GAP;
    return [name, {left, cell, middle: i => left + cell * (i + .5), centre: left + cell * values.length / 2}];
  }));
}
// Everything as text, so that a lesson's introduction can hold the same picture, standing still.
export function threadsPicture({arrays, threads, group}, {arrays: now = {}, hold = [], waits = [], reads = [], stores = []} = {}, label = '') {
  const at = layout(arrays), n = x => Math.round(x * 10) / 10, tip = label ? 'intro-tip' : 'tip';
  const box = ({name, values}) => {
    const {left, cell, middle, centre} = at[name], shown = now[name] ?? values;
    const read = new Set(reads.filter(([, to]) => to === name).map(([, , i]) => i)), stored = new Set(stores.filter(([, to]) => to === name).map(([, , i]) => i));
    return `<text class="c" x="${n(centre)}" y="42" text-anchor="middle">${name}</text>${shown.map((value, i) =>
      `<g class="cell${stored.has(i) ? ' is-new' : read.has(i) ? ' is-read' : ''}"><rect x="${n(left + i * cell)}" y="49" width="${n(cell)}" height="28"/><text x="${n(middle(i))}" y="68">${value}</text></g>`).join('')}`;
  };
  const line = (from, to) => `<path class="move is-on" d="M${from.map(n).join(' ')}L${to.map(n).join(' ')}" marker-end="url(#${tip})"/>`;
  return `<svg class="gpu-map" viewBox="0 0 320 240" role="img" ${label ? `aria-label="${label}"` : 'aria-labelledby="map-title map-say"'}>${label ? '' : '<title id="map-title">The arrays in the GPU’s memory above, and the threads that use them below</title>'}<defs><marker id="${tip}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.2" markerHeight="4.2" orient="auto"><path d="M0 0L10 5L0 10z"/></marker></defs><rect class="chip" x="1" y="1" width="318" height="86" rx="12"/><text class="s" x="11" y="20">GPU memory</text>${arrays.map(box).join('')}<rect class="chip" x="1" y="134" width="318" height="105" rx="12"/><text class="t" x="11" y="230">SM 1</text><text class="s" x="309" y="230" text-anchor="end">${group}</text>${Array.from({length: threads}, (_, i) => {
    const x = n(threadAt(i, threads)), idle = waits.includes(i), busy = [...reads, ...stores].some(([thread]) => thread === i);
    return `<g class="is-on${busy ? ' is-hot' : ''}"><g class="thread${idle ? ' is-idle' : ''}"><circle cx="${x}" cy="162" r="16"/><text class="number" x="${x}" y="167">${hold[i] ?? ''}</text></g><text class="s" x="${x}" y="194" text-anchor="middle">thread ${i}</text><text class="t" x="${x}" y="210" text-anchor="middle">${idle ? 'waits' : ''}</text></g>`;
  }).join('')}${reads.map(([thread, name, i]) => line([at[name].middle(i), 80], [threadAt(thread, threads), 143])).join('')}${stores.map(([thread, name, i]) => line([threadAt(thread, threads), 143], [at[name].middle(i), 80])).join('')}</svg>`;
}
// Draws the picture in a box, and gives the function that shows a place of the lesson.
export function drawThreads(box, map) {
  return place => { box.innerHTML = threadsPicture(map, place); };
}
