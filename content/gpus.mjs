// SPDX-License-Identifier: MIT
// The picture of the CPU and two GPUs, each with its own memory, for the lessons about two GPUs.
// `map` has `gpus: 2`, `cpu`, the arrays in the CPU's memory, and `gpu`, two lists with the arrays
// in GPU 0’s memory and in GPU 1’s memory. An array is {name, length}, and it keeps its place in every
// picture of the lesson. A place in the lesson can hold:
//   values  the values of the arrays, by name. An array without values is not there yet
//   on      the number of the selected GPU
//   moves   the copies at this line: 'cpu>0', 'cpu>1', '0>cpu', '1>cpu', '0>1' or '1>0'
//   marks   the names of the arrays that got new values at this line
//   runs    [gpu, kernel]: a kernel that runs on that GPU at this line
// `carry` gives each place the values of the places before it, so that a lesson names only what changes.
const n = x => Math.round(x * 10) / 10, CELL = 30, LEFT = [1, 172], WIDE = 147, TOP = 150;
const tips = id => `<defs><marker id="${id}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.2" markerHeight="4.2" orient="auto"><path d="M0 0L10 5L0 10z"/></marker></defs>`;

function row(name, length, values, x, y, mark, width) {
  const cell = Math.min(CELL, width / length), left = x + (width - cell * length) / 2;
  const cells = Array.from({length}, (_, i) => `<g class="cell${mark ? ' is-new' : ''}"><rect x="${n(left + i * cell)}" y="${y}" width="${n(cell)}" height="28"/><text x="${n(left + (i + .5) * cell)}" y="${y + 19}">${values?.[i] ?? ''}</text></g>`).join('');
  return `<g${values ? '' : ' opacity="0"'}><text class="c" x="${n(left)}" y="${y - 7}">${name}</text>${cells}</g>`;
}

export function gpusPicture({cpu, gpu}, {values = {}, on = null, moves = [], marks = [], runs = null} = {}, label = '') {
  const tip = label ? 'gpus-still-tip' : 'gpus-tip', deep = Math.max(...gpu.map(list => list.length)), foot = TOP + 128 + 52 * (deep - 1);
  const cpuRow = cpu.map(({name, length}) => ({name, length})), each = (300 - 16 * (cpu.length - 1)) / cpu.reduce((sum, {length}) => sum + length, 0);
  let x = 10;
  const cpuArrays = cpuRow.map(({name, length}) => {
    const width = Math.min(each, CELL) * length, part = row(name, length, values[name], x, 64, marks.includes(name), width);
    x += width + 16;
    return part;
  }).join('');
  const boxes = gpu.map((list, k) => {
    const left = LEFT[k], picked = on === k, ran = runs && runs[0] === k;
    return `<g class="is-on${picked ? ' is-hot' : ''}"><rect class="unit" x="${left}" y="${TOP}" width="${WIDE}" height="${foot - TOP}" rx="12"/></g>
<text class="h" x="${left + 10}" y="${TOP + 22}">GPU ${k}</text>${picked ? `<text class="t" x="${left + WIDE - 10}" y="${TOP + 22}" text-anchor="end">selected</text>` : ''}
<text class="s" x="${left + 10}" y="${TOP + 42}">its memory</text>
${list.map(({name, length}, r) => row(name, length, values[name], left + 10, TOP + 70 + 52 * r, marks.includes(name), WIDE - 20)).join('')}
${ran ? `<text class="t" x="${left + WIDE / 2}" y="${foot - 10}" text-anchor="middle">${runs[1]} runs here</text>` : ''}`;
  }).join('');
  const down = k => LEFT[k] + WIDE / 2, path = {
    'cpu>0': `M${down(0) - 12} 100L${down(0) - 12} ${TOP - 4}`, '0>cpu': `M${down(0) + 12} ${TOP - 2}L${down(0) + 12} 104`,
    'cpu>1': `M${down(1) - 12} 100L${down(1) - 12} ${TOP - 4}`, '1>cpu': `M${down(1) + 12} ${TOP - 2}L${down(1) + 12} 104`,
    '0>1': `M${LEFT[0] + WIDE + 2} ${TOP + 60}L${LEFT[1] - 4} ${TOP + 60}`, '1>0': `M${LEFT[1] - 2} ${TOP + 80}L${LEFT[0] + WIDE + 4} ${TOP + 80}`,
  };
  return `<svg class="gpu-map" viewBox="0 0 320 ${foot + 2}" role="img" ${label ? `aria-label="${label}"` : 'aria-labelledby="map-title map-say"'}>${label ? '' : '<title id="map-title">The CPU with its memory above, and two GPUs below, each with a memory of its own</title>'}${tips(tip)}
<rect class="chip" x="1" y="1" width="318" height="104" rx="12"/><text class="h" x="11" y="22">CPU</text><text class="s" x="308" y="22" text-anchor="end">CPU memory</text>${cpuArrays}
${boxes}${moves.map(move => `<path class="move is-on" d="${path[move]}" marker-end="url(#${tip})"/>`).join('')}</svg>`;
}

export const carry = places => {
  let values = {};
  return places.map(place => {
    values = {...values, ...place.values};
    return {...place, values};
  });
};

export function drawGpus(box, map) {
  return place => { box.innerHTML = gpusPicture(map, place); };
}
