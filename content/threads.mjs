// SPDX-License-Identifier: MIT
// The picture of a few threads and the arrays that they use, for lessons in which it matters what
// each thread reads, holds and stores. `map` has the `arrays`, as {name, values}, how many
// `threads` run, and `group`, the word for them. A place in the lesson can hold:
//   arrays  the values of an array from this place on, by its name
//   hold    what each thread holds, or '' for nothing
//   waits   the numbers of the threads that wait here
//   reads, stores   the arrows: [thread, name of the array, place]
// With `shared`, as {name, values}, each block has that array in its own shared memory. `blocks` says how many
// blocks the threads are in. Then a place can also hold:
//   shared  the values of all shared places, block after block
//   puts    the threads that store in shared memory, each in the place under it
//   takes   the arrows from shared memory: [thread, shared place]
//   numbers what the circles show in place of `hold`
// An array can have a `part`, as {name, from, count}: some of its places that have a name of their own. A frame shows it.
// `names` has the numbers of the threads, when the picture leaves some of them out.
const WIDTH = 320, CELL = 30, GAP = 24;
// Five threads stand a little closer, so that their names stay inside the box.
const threadAt = (i, threads) => threads > 4 ? 5 + (WIDTH - 10) * (i + .5) / threads : WIDTH * (i + .5) / threads;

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
export function threadsPicture({arrays, threads, group, names, shared, blocks = 1}, {arrays: now = {}, hold = [], numbers, waits = [], reads = [], stores = [], puts = [], takes = [], shared: inside} = {}, label = '') {
  const each = threads / blocks, wide = 318 / blocks - (blocks - 1) * 3, places = shared ? shared.values.length * blocks : 0;
  const home = i => (Math.floor(i / shared.values.length) + .5) * WIDTH / blocks + (i % shared.values.length - (shared.values.length - 1) / 2) * 34;
  const at = layout(arrays), n = x => Math.round(x * 10) / 10, tip = label ? 'intro-tip' : 'tip';
  const box = ({name, values, part}) => {
    const {left, cell, middle, centre} = at[name], shown = now[name] ?? values;
    const read = new Set(reads.filter(([, to]) => to === name).map(([, , i]) => i)), stored = new Set(stores.filter(([, to]) => to === name).map(([, , i]) => i));
    return `${part ? `<text class="c" x="${n(left)}" y="42">${name}</text><text class="c" x="${n(left + (part.from + part.count / 2) * cell)}" y="42" text-anchor="middle">${part.name}</text>` : `<text class="c" x="${n(centre)}" y="42" text-anchor="middle">${name}</text>`}${shown.map((value, i) =>
      `<g class="cell${stored.has(i) ? ' is-new' : read.has(i) ? ' is-read' : ''}"><rect x="${n(left + i * cell)}" y="49" width="${n(cell)}" height="28"/><text x="${n(middle(i))}" y="68">${value}</text></g>`).join('')}${part ? `<rect class="part" x="${n(left + part.from * cell)}" y="46" width="${n(part.count * cell)}" height="34" rx="4"/>` : ''}`;
  };
  // The shared place that a thread stores in: its own, or the only one of its block.
  const under = i => Math.floor(i / each) * (shared?.values.length ?? 0) + Math.min(i % each, (shared?.values.length ?? 1) - 1);
  const line = (from, to) => `<path class="move is-on" d="M${from.map(n).join(' ')}L${to.map(n).join(' ')}" marker-end="url(#${tip})"/>`;
  // The SMs with the threads. A block in the picture has an SM to itself.
  const chips = Array.from({length: blocks}, (_, k) => {
    const left = 1 + k * (wide + 6), middle = left + wide / 2, foot = shared ? 306 : 230;
    return `<rect class="chip" x="${n(left)}" y="134" width="${n(wide)}" height="${shared ? 181 : 105}" rx="12"/><text class="t" x="${n(left + 10)}" y="${foot}">SM ${k + 1}</text><text class="s" x="${n(left + wide - 10)}" y="${foot}" text-anchor="end">${blocks > 1 ? `block ${k}` : group}</text>${shared ? `<text class="s" x="${n(middle)}" y="286" text-anchor="middle">shared memory</text>` : ''}`;
  }).join('') + Array.from({length: places}, (_, i) => {
    const x = home(i), mark = puts.some(k => under(k) === i) ? ' is-new' : takes.some(([, from]) => from === i) ? ' is-read' : '';
    return `<g class="cell${mark}"><rect x="${n(x - 17)}" y="242" width="34" height="28"/><text x="${n(x)}" y="261">${(inside ?? Array(blocks).fill(shared.values).flat())[i]}</text></g>${i % shared.values.length ? '' : `<text class="c" x="${n(x - 24)}" y="261" text-anchor="end">${shared.name}</text>`}`;
  }).join('');
  return `<svg class="gpu-map" viewBox="0 0 320 ${shared ? 316 : 240}" role="img" ${label ? `aria-label="${label}"` : 'aria-labelledby="map-title map-say"'}>${label ? '' : '<title id="map-title">The arrays in the GPU’s memory above, and the threads that use them below</title>'}<defs><marker id="${tip}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.2" markerHeight="4.2" orient="auto"><path d="M0 0L10 5L0 10z"/></marker></defs><rect class="chip" x="1" y="1" width="318" height="86" rx="12"/><text class="s" x="11" y="20">GPU memory</text>${arrays.map(box).join('')}${chips}${Array.from({length: threads}, (_, i) => {
    const x = n(threadAt(i, threads)), idle = waits.includes(i), busy = [...reads, ...stores, ...takes, ...puts.map(k => [k])].some(([thread]) => thread === i);
    return `<g class="is-on${busy ? ' is-hot' : ''}"><g class="thread${idle ? ' is-idle' : ''}"><circle cx="${x}" cy="162" r="16"/><text class="number" x="${x}" y="167">${(numbers ?? hold)[i] ?? ''}</text></g><text class="s" x="${x}" y="194" text-anchor="middle">thread ${names?.[i] ?? i}</text><text class="t" x="${x}" y="210" text-anchor="middle">${idle ? 'waits' : ''}</text></g>`;
  }).join('')}${reads.map(([thread, name, i]) => line([at[name].middle(i), 80], [threadAt(thread, threads), 143])).join('')}${stores.map(([thread, name, i]) => line([threadAt(thread, threads), 143], [at[name].middle(i), 80])).join('')}${puts.map(i => line([threadAt(i, threads), 216], [home(under(i)), 239])).join('')}${takes.map(([i, from]) => line([home(from), 239], [threadAt(i, threads), 216])).join('')}</svg>`;
}
// Draws the picture in a box, and gives the function that shows a place of the lesson.
export function drawThreads(box, map) {
  return place => { box.innerHTML = threadsPicture(map, place); };
}
