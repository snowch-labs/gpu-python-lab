// SPDX-License-Identifier: MIT
// Pictures for step 3 of the chapter "Batches". The times were written down from runs of runtime-gpu
// v0.1.0-rc.7 with its declared numbers: they are times in the model, not of a GPU.
import {time} from '../timeline.mjs';

const WIDTH = 320, LEFT = 8, NAMES = 70, RIGHT = WIDTH - 8, HIGH = 30, BAR = 16;
const esc = text => String(text).replace(/<[^>]+>/g, '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'})[c]);
const n = x => Math.round(x * 100) / 100;

// The time of the whole data for each size of a batch, as bars on one scale. `upto` bars are shown.
export function sizesPicture(sizes, {upto = sizes.length, label = ''} = {}) {
  const most = Math.max(...sizes.map(([, us]) => us)), right = RIGHT - 66;
  const body = sizes.slice(0, upto).map(([size, us], k) => {
    const y = k * HIGH + 6;
    return `<text x="${LEFT}" y="${y + 13}" class="s">${size.toLocaleString('en')}</text><rect x="${NAMES}" y="${y}" width="${n(Math.max(1.2, (right - NAMES) * us / most))}" height="${BAR}" rx="2" class="tl-busy"/>`
      + `<text x="${RIGHT}" y="${y + 13}" class="s" text-anchor="end">${time(us)}</text>`;
  }).join('');
  const foot = sizes.length * HIGH + 22;
  return `<svg class="cycles-map timeline-map" viewBox="0 0 ${WIDTH} ${foot}" role="img" aria-label="${esc(label)}">${body}
<text x="${LEFT}" y="${foot - 4}" class="s">time in the model, by batch size</text></svg>`;
}

// The data in batches, and the GPU's buffer after the copy of one batch. `batch` is the batch from 0,
// `size` the places of the buffer. Places that the batch did not fill still hold the values of the batch
// before, and are marked "old". With `cut` the kernel gets only the places of this batch.
export function bufferPicture(values, size, {batch, cut = false, label = ''}) {
  const cell = 28, top = 26, low = 104, x0 = LEFT + 2, room = Math.floor((WIDTH - 2 * LEFT) / values.length);
  const first = batch * size, filled = values.slice(first, first + size), buffer = [];
  for (let b = 0; b <= batch; b++) values.slice(b * size, b * size + size).forEach((v, i) => { buffer[i] = {v, old: b < batch}; });
  const data = values.map((v, i) => {
    const here = i >= first && i < first + filled.length;
    return `<rect x="${x0 + i * room}" y="${top}" width="${room - 3}" height="${cell}" rx="3" class="${here ? 'tl-migrate' : 'tl-idle'}"/><text x="${x0 + i * room + (room - 3) / 2}" y="${top + 19}" class="s" text-anchor="middle">${v}</text>`;
  }).join('');
  const gaps = Array.from({length: Math.ceil(values.length / size) - 1}, (_, b) => `<path class="tl-lane" d="M${x0 + (b + 1) * size * room - 1.5} ${top - 6}V${top + cell + 6}"/>`).join('');
  const slots = buffer.map(({v, old}, i) => {
    const used = !cut || !old, x = x0 + i * room;
    return `<rect x="${x}" y="${low}" width="${room - 3}" height="${cell}" rx="3" class="${old ? 'tl-idle' : 'tl-migrate'}"/><text x="${x + (room - 3) / 2}" y="${low + 19}" class="s" text-anchor="middle">${v}</text>`
      + (old ? `<text x="${x + (room - 3) / 2}" y="${low + cell + 14}" class="s" text-anchor="middle">old</text>` : '')
      + (used ? `<path class="tl-lane" d="M${x} ${low + cell + (old ? 20 : 6)}h${room - 3}"/>` : '');
  }).join('');
  return `<svg class="cycles-map timeline-map" viewBox="0 0 ${WIDTH} ${low + cell + 50}" role="img" aria-label="${esc(label)}">
<text x="${LEFT}" y="16" class="s">x, in batches of ${size}</text>${data}${gaps}
<text x="${LEFT}" y="${low - 10}" class="s">d on the GPU</text>${slots}
<text x="${LEFT}" y="${low + cell + 44}" class="s">underlined: the places the kernel adds</text></svg>`;
}
