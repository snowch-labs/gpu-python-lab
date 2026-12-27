// SPDX-License-Identifier: MIT
// The still pictures at the top of the lessons about cycles. Each one shows the parts that the lesson
// speaks about, and never what happens in the program: that is the learner's guess.
const figure = (height, label, body, caption) => `<figure class="intro-picture"><svg class="gpu-map" viewBox="0 0 320 ${height}" role="img" aria-label="${label}">${body}</svg>
<figcaption>${caption}</figcaption></figure>`;
const text = (x, y, words, kind = 's', anchor = '') => `<text class="${kind}" x="${x}" y="${y}"${anchor ? ` text-anchor="${anchor}"` : ''}>${words}</text>`;
const box = (kind, x, y, w, h, rx = 8) => `<rect class="${kind}" x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}"/>`;
const cell = (x, y, w, h, words = '', kind = '') => `<g class="cell${kind}"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="3"/>${words === '' ? '' : `<text x="${x + w / 2}" y="${y + h / 2 + 5}">${words}</text>`}</g>`;
const defs = id => `<defs><marker id="${id}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.2" markerHeight="4.2" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z"/></marker></defs>`;
const arrow = (path, id) => `<path class="move is-on" d="${path}" marker-end="url(#${id})"/>`;
// The 32 threads of a warp as a row of dots.
const warp = (x, y, w, r = 3.4) => Array.from({length: 32}, (_, i) => `<circle cx="${Math.round((x + w * (i + .5) / 32) * 10) / 10}" cy="${y}" r="${r}"/>`).join('');

// 6.1: one warp on an SM, and the numbers outside of it.
export const warpAndMemory = figure(214, 'An SM with one warp of 32 threads and the cores that work for it. Below it, outside of the SM, is the GPU’s memory with the array a. One arrow goes up from memory to the SM, and one goes down.',
  `${defs('open-1')}${box('chip', 1, 1, 318, 104, 12)}${text(12, 22, 'SM', 't')}${text(308, 22, 'one warp, 32 threads', 's', 'end')}<g class="thread">${warp(10, 42, 300)}</g>
${box('unit', 10, 58, 300, 36)}${text(160, 81, 'cores: work out results', 's', 'middle')}
${arrow('M110 154V112', 'open-1')}${text(100, 138, 'read', 's', 'end')}${arrow('M210 110V152', 'open-1')}${text(220, 138, 'store')}
${box('memory', 1, 160, 318, 52, 10)}${text(12, 191, 'GPU memory', 't')}${cell(150, 172, 110, 28, 'a')}`,
  'The cores are inside the SM. The numbers of <code>a</code> are outside, in the GPU’s memory.');

// 6.2: the same SM with one warp, and with eight.
export const oneAndEight = figure(232, 'The same SM twice. In the first launch it holds one warp of 32 threads. In the second launch it holds eight warps.',
  `${box('chip', 1, 1, 318, 58, 12)}${text(12, 22, 'first launch', 't')}${text(308, 22, '1 warp', 's', 'end')}<g class="thread">${warp(10, 42, 300)}</g>
${box('chip', 1, 71, 318, 160, 12)}${text(12, 92, 'second launch', 't')}${text(308, 92, '8 warps', 's', 'end')}<g class="thread">${Array.from({length: 8}, (_, k) => warp(10, 110 + k * 15.5, 300)).join('')}</g>`,
  'Each row is one warp of 32 threads. Both launches run on one SM.');

// 6.3: eight blocks, and the room on two SMs.
export const blocksAndRoom = figure(194, 'Eight blocks of 1,024 threads in a row above, and two empty SMs below, each with room for 2,048 threads.',
  `${text(2, 16, '8 blocks of 1,024 threads', 't')}${Array.from({length: 8}, (_, k) => cell(2 + k * 40, 26, 36, 34, k)).join('')}
${[0, 1].map(k => `${box('chip', 1 + k * 162, 82, 156, 110, 12)}${text(13 + k * 162, 104, `SM ${k + 1}`, 't')}<rect class="room" x="${11 + k * 162}" y="114" width="136" height="68" rx="6"/>${text(79 + k * 162, 144, 'room for', 's', 'middle')}${text(79 + k * 162, 164, '2,048 threads', 's', 'middle')}`).join('')}`,
  'The blocks of the launch, and the room on the two SMs of the model GPU. The sizes are not to scale.');

// 6.4: where a copy of the numbers can stand.
export const caches = (name, caption) => figure(262, `Two SMs, each with a small L1 cache. Below them is the L2 cache, which both share. Below that is the GPU’s memory with the array ${name}. All caches are empty.`,
  `${box('chip', 1, 1, 318, 186, 12)}${[0, 1].map(k => `${box('unit', 9 + k * 154, 9, 148, 84)}${text(19 + k * 154, 28, `SM ${k + 1}`, 't')}${text(83 + k * 154, 48, 'L1 cache', 's', 'middle')}<rect class="room" x="${49 + k * 154}" y="56" width="68" height="28" rx="4"/>`).join('')}
${box('unit', 9, 132, 302, 46)}${text(19, 160, 'L2 cache', 't')}<rect class="room" x="126" y="141" width="68" height="28" rx="4"/>
${box('memory', 1, 208, 318, 52, 10)}${text(12, 239, 'GPU memory', 't')}${cell(126, 220, 68, 28, name)}`, caption);

// 9.1: the two things that a warp can wait for.
export const twoWaits = figure(214, 'An SM with the first warp of a launch and its cores. An arrow from the cores back to the warp stands for a result. Below the SM is the GPU’s memory. An arrow from there up to the warp stands for a number that is read.',
  `${defs('open-9')}${box('chip', 1, 1, 318, 120, 12)}${text(12, 22, 'SM', 't')}${text(308, 22, 'the first warp', 's', 'end')}<g class="thread">${warp(10, 40, 300)}</g>
${box('unit', 130, 78, 180, 34)}${text(220, 100, 'cores', 's', 'middle')}${arrow('M220 76V50', 'open-9')}${text(230, 68, 'a result')}
${arrow('M70 160V50', 'open-9')}${text(80, 146, 'a number from memory')}
${box('memory', 1, 162, 318, 50, 10)}${text(12, 192, 'GPU memory', 't')}${cell(150, 173, 110, 28, 'm')}`,
  'The warp waits for numbers from memory, and for results from the cores.');

// 9.2: what the two kernels do with a number.
export const onceOrMonthly = figure(158, 'Two kernels, each from the array m to the array out. The kernel once has one step, times year. The kernel monthly has 12 steps, each times month.',
  `${defs('open-92')}${[['once', 1], ['monthly', 12]].map(([name, steps], k) => {
    const y = 1 + k * 80, wide = 156 / steps;
    return `${box('chip', 1, y, 318, 74, 12)}${text(12, y + 20, name, 'c')}${text(308, y + 20, steps > 1 ? '12 times × month' : '1 time × year', 's', 'end')}
${cell(12, y + 32, 34, 28, 'm')}${arrow(`M48 ${y + 46}H70`, 'open-92')}${Array.from({length: steps}, (_, i) => cell(74 + i * wide, y + 32, wide, 28, steps > 1 ? '×' : '× year')).join('')}${arrow(`M232 ${y + 46}H254`, 'open-92')}${cell(260, y + 32, 48, 28, 'out')}`;
  }).join('')}`,
  'Each box with × is one multiplication.');

// 9.3: the readings of one sensor in the two arrays.
const grid = (x, y, rows, columns, on) => Array.from({length: rows * columns}, (_, i) => {
  const r = Math.floor(i / columns), c = i % columns;
  return cell(x + c * 13, y + r * 13, 13, 13, '', on(r, c) ? ' is-new' : '');
}).join('');
export const rowsAndColumns = figure(196, 'Two grids of numbers. In a, each sensor has a row, and the first 8 readings of sensor 0 stand side by side. In b, each sensor has a column, and the first 8 readings of sensor 0 stand below each other.',
  `${text(2, 18, 'a', 'c')}${text(20, 18, 'a row for each sensor')}${grid(2, 28, 4, 11, (r, c) => r === 0 && c < 8)}${text(150, 58, '…', 's')}
${text(182, 18, 'b', 'c')}${text(200, 18, 'a column for each')}${grid(182, 28, 11, 4, (r, c) => c === 0 && r < 8)}${text(238, 58, '…', 's')}
${text(2, 106, '…', 's')}${text(204, 188, '…', 's')}${text(2, 140, 'Filled: the 8 readings')}${text(2, 160, 'that thread 0 adds up.')}`,
  'The same readings in two forms. Only a part of each array is drawn.');
