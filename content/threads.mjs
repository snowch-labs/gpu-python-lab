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
  // No arrows run between the arrays and the threads of a still picture, so they stand closer.
  const lift = label ? 33 : 0, near = label ? shared ? 28 : 8 : 0;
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
    const left = 1 + k * (wide + 6), middle = left + wide / 2, foot = (shared ? 306 : 230) - near;
    return `<rect class="chip" x="${n(left)}" y="134" width="${n(wide)}" height="${(shared ? 181 : 105) - near}" rx="12"/><text class="t" x="${n(left + 10)}" y="${foot}">SM ${k + 1}</text><text class="s" x="${n(left + wide - 10)}" y="${foot}" text-anchor="end">${blocks > 1 ? `block ${k}` : group}</text>${shared ? `<text class="s" x="${n(middle)}" y="${286 - near}" text-anchor="middle">shared memory</text>` : ''}`;
  }).join('') + Array.from({length: places}, (_, i) => {
    const x = home(i), mark = puts.some(k => under(k) === i) ? ' is-new' : takes.some(([, from]) => from === i) ? ' is-read' : '';
    return `<g class="cell${mark}"><rect x="${n(x - 17)}" y="${242 - near}" width="34" height="28"/><text x="${n(x)}" y="${261 - near}">${(inside ?? Array(blocks).fill(shared.values).flat())[i]}</text></g>${i % shared.values.length ? '' : `<text class="c" x="${n(x - 24)}" y="${261 - near}" text-anchor="end">${shared.name}</text>`}`;
  }).join('');
  return `<svg class="gpu-map" viewBox="0 0 320 ${(shared ? 316 : 240) - lift - near}" role="img" ${label ? `aria-label="${label}"` : 'aria-labelledby="map-title map-say"'}>${label ? '' : '<title id="map-title">The arrays in the GPU’s memory above, and the threads that use them below</title>'}<defs><marker id="${tip}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.2" markerHeight="4.2" orient="auto"><path d="M0 0L10 5L0 10z"/></marker></defs><rect class="chip" x="1" y="1" width="318" height="86" rx="12"/><text class="s" x="11" y="20">GPU memory</text>${arrays.map(box).join('')}${lift ? `<g transform="translate(0 -${lift})">` : ''}${chips}${Array.from({length: threads}, (_, i) => {
    const x = n(threadAt(i, threads)), idle = waits.includes(i), busy = [...reads, ...stores, ...takes, ...puts.map(k => [k])].some(([thread]) => thread === i);
    return `<g class="is-on${busy ? ' is-hot' : ''}"><g class="thread${idle ? ' is-idle' : ''}"><circle cx="${x}" cy="162" r="16"/><text class="number" x="${x}" y="167">${(numbers ?? hold)[i] ?? ''}</text></g><text class="s" x="${x}" y="194" text-anchor="middle">thread ${names?.[i] ?? i}</text><text class="t" x="${x}" y="210" text-anchor="middle">${idle ? 'waits' : ''}</text></g>`;
  }).join('')}${reads.map(([thread, name, i]) => line([at[name].middle(i), 80], [threadAt(thread, threads), 143])).join('')}${stores.map(([thread, name, i]) => line([threadAt(thread, threads), 143], [at[name].middle(i), 80])).join('')}${puts.map(i => line([threadAt(i, threads), 216], [home(under(i)), 239])).join('')}${takes.map(([i, from]) => line([home(from), 239], [threadAt(i, threads), 216])).join('')}${lift ? '</g>' : ''}</svg>`;
}
const still = (height, label, body) => `<svg class="gpu-map" viewBox="0 0 320 ${height}" role="img" aria-label="${label}">${body}</svg>`;
// The threads of one block, each with its number, or i = ? when the number is the question. The array stands above.
export function blockPicture({name, places, numbers}, label) {
  const cell = 30, left = (WIDTH - cell * places) / 2, count = numbers.length;
  return still(numbers[0] === '' ? 198 : 184, label, `<rect class="chip" x="1" y="1" width="318" height="86" rx="12"/><text class="s" x="11" y="20">GPU memory</text><text class="c" x="160" y="42" text-anchor="middle">${name}</text>${Array.from({length: places}, (_, i) => `<g class="cell"><rect x="${left + cell * i}" y="49" width="${cell}" height="28"/><text x="${left + cell * (i + .5)}" y="68">0</text></g>`).join('')}<rect class="chip" x="1" y="101" width="318" height="${numbers[0] === '' ? 96 : 82}" rx="12"/><text class="t" x="11" y="120">Block</text>${numbers.map((number, i) => {
    const x = Math.round(WIDTH * (i + .5) / count * 10) / 10;
    return `<g class="is-on"><g class="thread"><circle cx="${x}" cy="149" r="16"/>${number === '' ? '' : `<text class="number" x="${x}" y="154">${number}</text>`}</g>${number === '' ? `<text class="s" x="${x}" y="184" text-anchor="middle">i = ?</text>` : ''}</g>`;
  }).join('')}`);
}
// One warp on an SM. Below each thread stands what it has to do, in one or two lines.
export function warpPicture(jobs, label) {
  return still(158, label, `<rect class="chip" x="1" y="1" width="318" height="156" rx="12"/><rect class="block" x="9" y="9" width="302" height="100" rx="8"/><text class="t" x="19" y="28">One warp with four threads</text>${jobs.map((lines, i) => {
    const x = [44, 121, 199, 276][i];
    return `<g class="is-on"><g class="thread"><circle cx="${x}" cy="53" r="16"/><text class="number" x="${x}" y="58">${i}</text></g>${lines.map((words, k) => `<text class="s" x="${x}" y="${84 + 15 * k}" text-anchor="middle">${words}</text>`).join('')}</g>`;
  }).join('')}<text class="t" x="11" y="128">SM with many cores</text>${Array.from({length: 32}, (_, i) => `<rect class="core" x="${Math.round((12 + 9.3 * i) * 10) / 10}" y="135" width="7" height="13" rx="1.5"/>`).join('')}`);
}
// Draws the picture in a box, and gives the function that shows a place of the lesson.
export function drawThreads(box, map) {
  return place => { box.innerHTML = threadsPicture(map, place); };
}
const tip = '<defs><marker id="intro-tip" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.2" markerHeight="4.2" orient="auto"><path d="M0 0L10 5L0 10z"/></marker></defs>';
// Rows of numbers, one under the other, each with its name on the left. An arrow [row, from, to] runs from a place
// of a row to a place in the row below. A mark [row, place, kind] gives a cell the class is-read or is-new.
export function rowsPicture(rows, {arrows = [], marks = []}, label) {
  const cell = 34, left = 104, y = r => 12 + 56 * r, x = i => left + cell * i + cell / 2, last = y(rows.length - 1);
  const kind = (r, i) => marks.find(([row, place]) => row === r && place === i)?.[2];
  return still(last + 42, label, `${tip}<rect class="chip" x="1" y="1" width="318" height="${last + 40}" rx="12"/>${rows.map(({name, values}, r) =>
    `<text class="s" x="${left - 10}" y="${y(r) + 19}" text-anchor="end">${name}</text>${values.map((value, i) =>
      `<g class="cell${kind(r, i) ? ` ${kind(r, i)}` : ''}"><rect x="${left + cell * i}" y="${y(r)}" width="${cell}" height="28"/><text x="${x(i)}" y="${y(r) + 19}">${value}</text></g>`).join('')}`).join('')}${arrows.map(([r, from, to]) =>
    `<path class="move is-on" d="M${x(from)} ${y(r) + 31}L${x(to)} ${y(r + 1) - 4}" marker-end="url(#intro-tip)"/>`).join('')}`);
}
// Matrices side by side, with a sign between two of them, and a line of words below. A matrix is
// {name, rows, marks}, and a mark [row, column, kind] gives a cell the class is-read or is-new.
export function matrixPicture(matrices, signs, words, label) {
  const cell = 30, gap = 34, wide = ({rows}) => rows[0].length * cell, high = Math.max(...matrices.map(({rows}) => rows.length)) * cell;
  let left = (WIDTH - matrices.reduce((sum, m) => sum + wide(m), 0) - gap * (matrices.length - 1)) / 2;
  const parts = matrices.map((m, k) => {
    const at = left, kind = (r, c) => m.marks?.find(([row, column]) => row === r && column === c)?.[2];
    left += wide(m) + gap;
    return `<text class="c" x="${at + wide(m) / 2}" y="28" text-anchor="middle">${m.name}</text>${m.rows.map((row, r) => row.map((value, c) =>
      `<g class="cell${kind(r, c) ? ` ${kind(r, c)}` : ''}"><rect x="${at + c * cell}" y="${38 + r * cell}" width="${cell}" height="${cell}"/><text x="${at + c * cell + cell / 2}" y="${58 + r * cell}">${value}</text></g>`).join('')).join('')}${signs[k] ? `<text class="h" x="${at + wide(m) + gap / 2}" y="${44 + high / 2}" text-anchor="middle">${signs[k]}</text>` : ''}`;
  });
  return still(high + 76, label, `<rect class="chip" x="1" y="1" width="318" height="${high + 74}" rx="12"/>${parts.join('')}<text class="s" x="160" y="${high + 62}" text-anchor="middle">${words}</text>`);
}
// A table with one row for each line that the threads have run so far, and one column for each thread.
// A place with `row: [what, ...cells]` adds a row, and the row of the place that shows is marked.
// `upTo` is that place, counted from 0. The whole table stands on paper and for a page without scripts.
export function lineTable(places, upTo = places.length - 1) {
  const rows = places.slice(0, upTo + 1).map((place, k) => [place, k]).filter(([{row}]) => row);
  const count = places.find(({row}) => row)?.row.length - 1;
  if (!count) return '';
  const head = Array.from({length: count}, (_, i) => `<th scope="col" aria-label="thread ${i}">${i}</th>`).join('');
  return `<table class="line-table"><caption>What each thread does, line by line</caption><thead><tr><td></td><th scope="colgroup" colspan="${count}">thread</th></tr><tr><th scope="col">Line</th>${head}</tr></thead><tbody>${rows.map(([{from, row: [what, ...cells]}, k]) =>
    `<tr${k === upTo ? ' class="is-here"' : ''}><th scope="row">${from} <span>${what}</span></th>${cells.map(cell => `<td>${cell}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
}
