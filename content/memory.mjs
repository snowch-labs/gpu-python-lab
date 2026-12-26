// SPDX-License-Identifier: MIT
// The picture of one warp and the GPU's memory, for lessons about requests to memory. Memory is
// drawn as the rows of arrays, each row cut into pieces of 32 bytes. `map` has
//   memory   {name, rows, pieces}, or a list of them: each array, how many rows it has, and how many
//            pieces make one row
//   threads  how many threads the warp has (32)
// A place in the lesson can hold:
//   work     true when the threads of the warp run this line
//   pieces   the pieces that this line asks for, as [row, piece], or [name, row, piece] with more arrays
//   count    the number of requests that the picture names, when it is not the number of pieces
const WIDTH = 320;
const esc = text => String(text).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'})[c]);

export function memoryPicture({memory, threads = 32}, {work = false, pieces: asked = [], count, say = ''} = {}) {
  const arrays = [memory].flat(), step = (WIDTH - 16) / threads, x0 = 8, top = 16;
  const taken = new Set(asked.map(p => (p.length === 2 ? [arrays[0].name, ...p] : p).join(' ')));
  let svg = '';
  for (let t = 0; t < threads; t++) svg += `<circle cx="${x0 + step * (t + .5)}" cy="${top}" r="3.6" class="memory-thread${work ? ' is-busy' : ''}"/>`;
  svg += `<text x="${x0}" y="${top + 24}" class="s">${threads} threads of one warp</text>`;
  const requests = count ?? taken.size;
  svg += `<text x="${WIDTH - 8}" y="${top + 24}" class="s memory-count" text-anchor="end">${work ? `${requests} ${requests === 1 ? 'request' : 'requests'}` : ''}</text>`;
  const allRows = arrays.reduce((sum, {rows}) => sum + rows, 0);
  let y = 80;
  for (const {name, rows, pieces, words} of arrays) {
    const cellW = Math.min(64, (WIDTH - 64) / pieces), cellH = Math.max(4, Math.min(14, 230 / allRows)), left = (WIDTH - cellW * pieces) / 2 + 12;
    svg += `<text x="${x0}" y="${y}" class="s">${words ?? `Memory of ${esc(name)}: ${rows} ${rows === 1 ? 'row' : 'rows'}, each of ${pieces} pieces of 32 bytes`}</text>`;
    y += 10;
    for (let row = 0; row < rows; row++) {
      for (let piece = 0; piece < pieces; piece++) {
        const on = taken.has(`${name} ${row} ${piece}`);
        svg += `<rect x="${left + piece * cellW + 1}" y="${y + row * cellH + .5}" width="${cellW - 2}" height="${cellH - 1}" rx="1.5" class="memory-piece${on ? ' is-asked' : ''}"/>`;
      }
      if (rows > 1 && row % 8 === 0) svg += `<text x="${left - 6}" y="${y + row * cellH + cellH - 1}" class="s" text-anchor="end">${row}</text>`;
    }
    y += rows * cellH + 28;
  }
  return `<svg class="memory-map" viewBox="0 0 ${WIDTH} ${y - 14}" role="img" aria-label="${esc(say.replace(/<[^>]+>/g, ''))}">${svg}</svg>`;
}

export function drawMemory(box, map) {
  return place => { box.innerHTML = memoryPicture(map, place); };
}
