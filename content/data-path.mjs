// SPDX-License-Identifier: MIT
// The path of data in part 3: from the CPU's memory over the link into the GPU's memory, and back.
// With `disk`, a disk stands left of the CPU. With `direct`, a second path goes from the disk straight
// to the GPU, as the course's model draws it. Both arrows of a path have the same width, so that the
// picture does not say that one way is faster.
const box = (x, y, w, h, title, words) => `<rect class="chip" x="${x}" y="${y}" width="${w}" height="${h}" rx="10"/><text class="t" x="${x + 10}" y="${y + 22}">${title}</text>${words.map((word, k) => `<text class="s" x="${x + 10}" y="${y + 44 + 18 * k}">${word}</text>`).join('')}`;
const tip = '<defs><marker id="path-tip" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.2" markerHeight="4.2" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z"/></marker></defs>';
const arrow = (d, dashed = false) => `<path class="part" d="${d}" marker-end="url(#path-tip)"${dashed ? ' stroke-dasharray="6 5"' : ''}/>`;

export function pathPicture(label, {disk = false, direct = false} = {}) {
  const top = disk ? 0 : 0, height = direct ? 178 : 132;
  const left = disk ? 110 : 8, gpu = 216;
  const body = [
    disk ? box(8, 8, 74, 92, 'disk', ['files']) + arrow('M84 54H104') : '',
    box(left, 8, disk ? 84 : 120, 92, 'CPU', ['memory']),
    box(gpu, 8, 96, 92, 'GPU', ['memory', 'SMs']),
    arrow(`M${left + (disk ? 84 : 120) + 4} 40H${gpu - 6}`),
    arrow(`M${gpu - 4} 72H${left + (disk ? 84 : 120) + 6}`),
    `<text class="s" x="${(left + (disk ? 84 : 120) + gpu) / 2}" y="${top + 122}" text-anchor="middle">the link</text>`,
    direct ? arrow(`M45 102V160H${gpu + 48}V106`, true) + `<text class="s" x="${(45 + gpu + 48) / 2}" y="152" text-anchor="middle">the direct path</text>` : '',
  ].join('');
  return `<svg class="gpu-map" viewBox="0 0 320 ${height}" role="img" aria-label="${label}">${tip}${body}</svg>`;
}
