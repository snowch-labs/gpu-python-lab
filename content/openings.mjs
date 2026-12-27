// SPDX-License-Identifier: MIT
// Still pictures at the top of lessons, as SVG text. Each one shows the parts that the lesson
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

// 4.1: a missing result among zeros, and among marks.
export const zerosAndMarks = figure(150, 'Two rows of three places, each after a kernel that left out the last result. The 8 and the first 0 are real results. In the row that was filled with zeros, the last place holds 0. In the row that was filled with minus 1, it holds minus 1.',
  [['filled with 0 first', 0, 0], ['filled with -1 first', -1, 1]].map(([words, last, k]) => {
    const y = 8 + k * 72;
    return `${text(2, y + 28, words)}${[8, 0, last].map((value, i) => cell(146 + i * 58, y, 54, 34, value)).join('')}${text(289, y + 54, 'no result', 's', 'middle')}`;
  }).join(''),
  'No thread stored a result in the last place. Among zeros it looks like a real 0. The mark -1 shows it.');

// 7.1: a 2D array as it lies in memory, and one piece of it.
export const rowAfterRow = figure(203, 'The first three rows of the array m below each other. Below them the same rows lie in memory one after the other. A bracket at the start of row 0 marks one piece of 32 bytes, which holds 8 numbers.',
  `${text(2, 18, 'm', 'c')}${text(20, 18, 'as you write it')}${[0, 1, 2].map(r => cell(2, 26 + r * 24, 200, 24, `row ${r}`)).join('')}${text(102, 116, '…', 's', 'middle')}
${text(2, 134, 'in memory')}${[0, 1, 2].map(r => cell(2 + r * 98, 142, 98, 26, `row ${r}`)).join('')}${text(302, 160, '…')}
<path class="thin" d="M3 173v7h22v-7"/>${text(2, 197, 'one piece: 32 bytes, 8 numbers')}`,
  'Memory has no rows and columns. It holds row 0, then row 1, and so on.');

// 7.2: how wide the two types are, to scale.
export const fourAndEight = figure(142, 'Three bars to scale. A piece of memory is 32 bytes wide. A number of type float32 is 4 bytes wide, and a number of type float64 is 8 bytes wide.',
  `${cell(2, 4, 316, 30, 'one piece: 32 bytes')}${[['np.float32', 4, 0], ['np.float64', 8, 1]].map(([name, bytes, k]) => `${cell(2, 54 + k * 46, 316 * bytes / 32, 30, '', ' is-new')}${text(92, 74 + k * 46, name, 'c')}${text(184, 74 + k * 46, `${bytes} bytes`)}`).join('')}`,
  'One piece of memory, and one number of each type, drawn to scale.');

// 7.3: the threads of a block of 32 x 32, and its first warp.
export const blockOfRows = figure(206, 'A square of 32 by 32 threads. The number x goes from 0 to 31 to the right, and y from 0 to 31 downwards. The top row, with y 0, is marked as the first warp.',
  `${text(40, 16, 'x = 0')}${text(238, 16, 'x = 31', 's', 'end')}${text(32, 38, 'y = 0', 's', 'end')}${text(32, 196, '31', 's', 'end')}
${box('unit', 38, 24, 202, 180, 4)}<rect class="is-first" x="40" y="26" width="198" height="18" rx="3"/><g class="thread">${warp(42, 35, 194, 2.4)}</g>${Array.from({length: 7}, (_, r) => `<g class="thread">${warp(42, 58 + r * 14, 194, 2.4)}</g>`).join('')}${text(139, 164, '…', 's', 'middle')}<g class="thread">${warp(42, 192, 194, 2.4)}</g>
${text(250, 34, 'the first')}${text(250, 52, 'warp')}`,
  'Each row of the block is one warp of 32 threads.');

// 7.4: what it means to turn an array.
const letters = ['A', 'B', 'C', 'D'];
export const turned = figure(168, 'Two arrays of four rows and four columns. The top row of m holds A, B, C and D. In out, the same letters stand in the first column, from top to bottom.',
  `${text(66, 18, 'm', 'c', 'middle')}${text(254, 18, 'out', 'c', 'middle')}${defs('open-74')}${arrow('M142 96H176', 'open-74')}
${[2, 190].map((x, k) => Array.from({length: 16}, (_, i) => { const r = i >> 2, c = i % 4, on = k ? c === 0 : r === 0; return cell(x + c * 32, 28 + r * 34, 32, 34, on ? letters[k ? r : c] : '', on ? ' is-new' : ''); }).join('')).join('')}`,
  'Turned: row 0 of <code>m</code> becomes column 0 of <code>out</code>.');

// 8.1: which numbers three threads read.
export const threeEach = figure(166, 'Five numbers of the array a, and three threads below them. Three arrows come down to each thread: from the number above it, and from the neighbours on both sides. Three arrows leave the number in the middle.',
  `${defs('open-81')}${Array.from({length: 5}, (_, i) => cell(20 + i * 56, 24, 56, 32, `a[${i + 3}]`, i === 2 ? ' is-read' : '')).join('')}${text(2, 16, 'a', 'c')}
${[1, 2, 3].map(i => [-1, 0, 1].map(d => arrow(`M${48 + (i + d) * 56 - d * 9} 58L${48 + i * 56 + d * 7} 113`, 'open-81')).join('')).join('')}
${[1, 2, 3].map(i => `<circle cx="${48 + i * 56}" cy="130" r="13"/><text class="number" x="${48 + i * 56}" y="135">${i + 3}</text>`).join('')}${text(160, 162, 'threads', 's', 'middle')}`,
  'Threads 4, 5 and 6 all read <code>a[5]</code>.');

// 8.2: a full warp, and the warp of a block of 8 threads.
export const fullAndNearlyEmpty = figure(118, 'Two warps with 32 places each. In the first all places have a thread. In the second, a block of 8 threads fills 8 places, and 24 stay empty.',
  [['32 threads in a warp', 32], ['a block of 8 threads', 8]].map(([words, count], k) => {
    const y = 4 + k * 58;
    return `${text(2, y + 12, words)}${Array.from({length: 32}, (_, i) => `<rect class="${i < count ? 'is-place' : 'room'}" x="${2 + i * 9.9}" y="${y + 20}" width="8.2" height="20" rx="2"/>`).join('')}`;
  }).join(''),
  'Filled: a place with a thread. Dashed: an empty place.');

// 8.3: the first round of a sum in a smaller warp.
export const firstRound = figure(140, 'A smaller example with eight threads in a row, each with a value. It would start with step 4: threads 0, 1, 2 and 3 add the values of threads 4, 5, 6 and 7.',
  `${defs('open-83')}${[0, 1, 2, 3].map(i => `<path class="move is-on" d="M${180 + i * 40} 78C${170 + i * 40} ${28 + i * 5} ${30 + i * 40} ${28 + i * 5} ${21 + i * 40} 76" marker-end="url(#open-83)"/>`).join('')}
${Array.from({length: 8}, (_, i) => `<circle cx="${20 + i * 40}" cy="94" r="14"/><text class="number" x="${20 + i * 40}" y="99">${i}</text>`).join('')}${text(160, 132, 'threads', 's', 'middle')}${text(2, 16, 'step = 4', 'c')}`,
  'A smaller example: 8 threads would start with <code>step</code> = 4. Thread 0 adds the value of thread 4, and so on.');

// 4.3: the same division, worked out in two ways. The digits are lost where the result is kept.
export const twoWays = figure(206, 'The numbers in a go two ways. On the left the GPU divides them, and got keeps about 7 digits of each result. On the right the CPU divides them, and want keeps about 16 digits. Then got and want are compared.',
  `${defs('open-43')}${cell(120, 2, 80, 28, 'a')}${arrow('M140 34L84 56', 'open-43')}${arrow('M180 34L236 56', 'open-43')}
${[['the GPU divides', 'about 7 digits', 'got', 2], ['the CPU divides', 'about 16 digits', 'want', 166]].map(([who, digits, name, x]) => `${box('chip', x, 60, 152, 36)}${text(x + 76, 83, who, 't', 'middle')}${arrow(`M${x + 76} 100V126`, 'open-43')}${cell(x + 36, 130, 80, 28, name)}${text(x + 76, 176, digits, 's', 'middle')}`).join('')}
${text(160, 149, 'equal?', 's', 'middle')}${text(160, 200, 'compared pair by pair', 's', 'middle')}`,
  'Two ways to divide the same four numbers.');

// 4.4: the order in which one thread adds.
export const oneAfterTheOther = figure(168, 'Five numbers in a row: 100000000 and four times 2. One thread adds them from left to right to a total of the type float32.',
  `${defs('open-44')}${cell(2, 4, 118, 32, '100000000')}${[0, 1, 2, 3].map(i => cell(128 + i * 48, 4, 40, 32, 2)).join('')}${arrow('M20 54H300', 'open-44')}
${text(160, 76, 'one thread adds them in this order', 's', 'middle')}${arrow('M160 86V110', 'open-44')}${cell(90, 116, 140, 30, 'total')}${text(160, 164, 'np.float32: about 7 digits', 's', 'middle')}`,
  'The large number comes first, and then the four small ones.');

// 12.2: the steps of softmax. No result is drawn.
export const softmaxSteps = figure(252, 'The four scores 90, 89, 90 and 87. Each goes through math.exp. The four results are added up to one total. Then each result is divided by the total, which gives the four probabilities p. The results are left open.',
  `${defs('open-122')}${text(2, 23, 's', 'c')}${text(2, 97, 'e', 'c')}${text(2, 237, 'p', 'c')}${[90, 89, 90, 87].map((score, i) => {
    const x = 24 + i * 62, m = x + 26;
    return `${cell(x, 4, 52, 28, score)}${arrow(`M${m} 36V74`, 'open-122')}${cell(x, 78, 52, 28, '?')}${arrow(`M${m} 110V136`, 'open-122')}${arrow(`M${m} 176V214`, 'open-122')}${cell(x, 218, 52, 28, '?')}`;
  }).join('')}${cell(24, 140, 238, 32, 'total = ?')}${text(268, 52, 'exp')}${text(268, 129, 'add')}${text(268, 200, 'divide')}`,
  'The steps from the scores <code>s</code> to the probabilities <code>p</code>.');
