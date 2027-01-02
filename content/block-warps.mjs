// SPDX-License-Identifier: MIT
// The picture of one block cut into warps of 32 threads, for the lesson that names the warp. `map` has
// `sm`, the number of threads in the block, and `rows`, the names of the arrays whose values the
// picture writes as a line of text. A place in the lesson can hold:
//   warp    the number of the warp that the SM gives the line to. Its threads run the line
//   values  the text of each array, by name, from this place on
// `carry` in content/gpus.mjs is not needed: each place names the values that it shows.
const n = x => Math.round(x * 10) / 10, SLOT = 7.2, LEFT = 65, TOP = 150, GAP = 54;
const tip = id => `<defs><marker id="${id}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.2" markerHeight="4.2" orient="auto"><path d="M0 0L10 5L0 10z"/></marker></defs>`;

export function blockPicture({sm: threads, rows: memory}, {from, warp = null, values = {}} = {}, label = '') {
  const count = Math.ceil(threads / 32), foot = TOP + GAP * count + 2, id = label ? 'warps-still-tip' : 'warps-tip';
  const rows = Array.from({length: count}, (_, k) => {
    const y = TOP + GAP * k, first = 32 * k, last = Math.min(threads, first + 32) - 1, empty = 32 - (last - first + 1);
    const slots = Array.from({length: 32}, (_, s) => first + s <= last
      ? `<g class="cell${warp === k ? ' is-new' : ''}"><rect x="${n(LEFT + s * SLOT)}" y="${y}" width="${n(SLOT - 1)}" height="16"/></g>`
      : `<rect class="room" x="${n(LEFT + s * SLOT)}" y="${y}" width="${n(SLOT - 1)}" height="16"/>`).join('');
    return `<g${warp === k ? ' class="is-hot"' : ''}><text class="t" x="11" y="${y + 13}">warp ${k}</text>${slots}
<text class="s" x="${LEFT}" y="${y + 34}">threads ${first} to ${last}${warp !== null && warp !== k ? ', waiting for its line' : empty ? `, ${empty} places empty` : ''}</text></g>`;
  }).join('');
  const give = warp === null ? '' : `<rect class="unit" x="60" y="100" width="200" height="26" rx="13"/><text class="t" x="160" y="118" text-anchor="middle">SM gives line ${from} to warp ${warp}</text>
<path class="move is-on" d="M262 113H303V${TOP + GAP * warp - 3}" marker-end="url(#${id})"/>`;
  const lines = memory.map((name, r) => `<text class="c" x="11" y="${44 + 22 * r}">${name}</text><text class="c" x="${LEFT}" y="${44 + 22 * r}">${values[name] ?? ''}</text>`).join('');
  const high = 34 + 22 * memory.length;
  return `<svg class="gpu-map" viewBox="0 0 320 ${foot + 4}" role="img" ${label ? `aria-label="${label}"` : 'aria-labelledby="map-title map-say"'}>${label ? '' : '<title id="map-title">The GPU’s memory above, and below it one SM with a block cut into warps of 32 threads</title>'}${tip(id)}
<rect class="chip" x="1" y="1" width="318" height="${high}" rx="12"/><text class="s" x="11" y="20">GPU memory</text>${lines}
<rect class="chip" x="1" y="${high + 10}" width="318" height="${foot - high - 8}" rx="12"/><text class="h" x="11" y="${high + 32}">SM</text><text class="s" x="308" y="${high + 32}" text-anchor="end">one block of ${threads} threads</text>
${give}${rows}</svg>`;
}

// The whole chapter in one still picture: a launch of `blocks` blocks of `threads` threads. Each block runs
// on one SM, and each SM cuts its block into warps of 32. The numbers are those of cuda.grid(1), so a
// warp never mixes the threads of two blocks. A small box is a thread, and a dashed box an empty place in a warp.
// Grey bars are kept for cores, as in the pictures of later lessons.
export function launchPicture({blocks, threads}, label) {
  const wide = (318 - 6 * (blocks - 1)) / blocks, count = Math.ceil(threads / 32), slot = (wide - 16) / 32;
  const parts = Array.from({length: blocks}, (_, b) => {
    const left = 1 + b * (wide + 6), middle = left + wide / 2, first = b * threads;
    const warps = Array.from({length: count}, (_, k) => {
      const y = 150 + 46 * k, from = first + 32 * k, to = Math.min(first + threads, from + 32) - 1;
      const slots = Array.from({length: 32}, (_, s) => from + s <= to
        ? `<g class="cell"><rect x="${n(left + 8 + s * slot)}" y="${y + 6}" width="${n(slot - 1)}" height="14"/></g>`
        : `<rect class="warp-empty" x="${n(left + 8 + s * slot)}" y="${y + 6}" width="${n(slot - 1)}" height="14"/>`).join('');
      return `<text class="s" x="${n(left + 8)}" y="${y}">warp ${k}: ${from} to ${to}</text><g class="slots">${slots}</g>`;
    }).join('');
    return `<rect class="block" x="${n(left + 4)}" y="40" width="${n(wide - 8)}" height="50" rx="8"/><text class="t" x="${n(middle)}" y="60" text-anchor="middle">Block ${b}</text><text class="s" x="${n(middle)}" y="79" text-anchor="middle">threads ${first} to ${first + threads - 1}</text>
<path class="move is-on" d="M${n(middle)} 92V108" marker-end="url(#launch-tip)"/>
<rect class="chip" x="${n(left)}" y="112" width="${n(wide)}" height="${46 * count + 22}" rx="12"/><text class="t" x="${n(left + 8)}" y="132">SM ${b}</text>${warps}`;
  }).join('');
  return `<svg class="gpu-map" viewBox="0 0 320 ${46 * count + 138}" role="img" aria-label="${label}">${tip('launch-tip')}
<text class="c" x="160" y="22" text-anchor="middle">[${blocks}, ${threads}]: ${blocks} blocks of ${threads} threads</text>${parts}</svg>`;
}

export function drawBlock(box, map) {
  return place => { box.innerHTML = blockPicture(map, place); };
}
