// SPDX-License-Identifier: MIT
// The pictures of cycles, for step 3 of a lesson and for the box below Output (src/cycles.mjs).
// A cycle is one tick of the model GPU's clock. In each cycle a warp is in one of these states. The
// letters are those of the runtime's timeline, and `field` is the runtime's name for the sum.
export const STATES = [
  {letter: 'I', field: 'issued', words: 'starts an instruction'},
  {letter: 'V', field: 'value', words: 'waits for a result'},
  {letter: 'M', field: 'memory', words: 'waits for memory'},
  {letter: 'T', field: 'turn', words: 'waits for its turn'},
  {letter: 'U', field: 'unit', words: 'waits for free cores'},
  {letter: 'B', field: 'barrier', words: 'waits at a barrier'},
  {letter: 'F', field: 'instruction', words: 'gets its next instruction'},
  {letter: 'E', field: 'finishing', words: 'waits for its last stores'},
];
const WIDTH = 320, LEFT = 8, WIDE = WIDTH - 2 * LEFT, TALL = 26, LOW = 14;
const esc = text => String(text).replace(/<[^>]+>/g, '').replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'})[c]);
const n = x => Math.round(x * 100) / 100;
export const number = value => String(value).replace(/\B(?=(\d{3})+$)/g, ',');
const svg = (height, label, body) => `<svg class="cycles-map" viewBox="0 0 ${WIDTH} ${height}" role="img" aria-label="${esc(label)}">${body}</svg>`;
// A cycle in which the warp starts an instruction is tall, and a cycle in which it waits is low.
const bar = (letter, x, width, y, rest = '') => {
  const height = letter === 'I' ? TALL : LOW;
  return `<rect x="${n(x)}" y="${y + TALL - height}" width="${n(Math.max(.8, width))}" height="${height}" class="cycles-${letter}${rest}"/>`;
};

// A row of cycles in short form: 'I M472 I V7' is one I, 472 times M, one I and 7 times V.
export const row = text => text.split(' ').map(part => part[0].repeat(Number(part.slice(1) || 1))).join('');

// The states that a picture uses, as a list with the number of cycles of each.
export const key = (counts, unit = true) => `<ul class="cycles-key">${STATES.filter(({letter}) => counts[letter]).map(({letter, words}) =>
  `<li><i class="cycles-swatch is-${letter}"></i><span>${words}</span>${unit ? `<b>${number(counts[letter])}</b>` : ''}</li>`).join('')}</ul>`;

// All cycles of one warp in one bar, sorted by state. `whole` is the number of cycles of the full
// width, so that two bars can be compared.
export function shareBar(counts, {whole, label = ''} = {}) {
  const total = STATES.reduce((sum, {letter}) => sum + (counts[letter] ?? 0), 0);
  let x = LEFT, body = '';
  for (const {letter} of STATES) if (counts[letter]) {
    const width = WIDE * counts[letter] / (whole ?? total);
    body += bar(letter, x, Math.max(1.5, width - 1), 4);
    x += width;
  }
  return svg(38, label, body);
}

// Some warps, cycle by cycle: a row of boxes for each warp, `steps` with one letter for each cycle.
// Only the first `upto` cycles are drawn, the others stay open. `mark` frames one cycle.
export function turnsPicture(rows, {upto, label = '', foot = ''} = {}) {
  const long = Math.max(...rows.map(({steps}) => steps.length)), cell = WIDE / long, high = TALL + 26;
  let body = '';
  rows.forEach(({name, steps}, r) => {
    const y = 18 + r * high;
    body += `<text x="${LEFT}" y="${y - 4}" class="s">${esc(name)}</text>`;
    [...steps].forEach((letter, i) => {
      body += upto === undefined || i < upto ? bar(letter, LEFT + i * cell + .5, cell - 1, y) : `<rect x="${n(LEFT + i * cell + 1)}" y="${y + TALL - LOW}" width="${n(cell - 2)}" height="${LOW}" class="cycles-open"/>`;
    });
  });
  const y = 18 + rows.length * high;
  return svg(y + (foot ? 4 : -14), label, `${body}${foot ? `<text x="${LEFT}" y="${y - 4}" class="s">${esc(foot)}</text>` : ''}`);
}

// One warp from its first cycle to its last, in the order of time. `parts` is a list of
// [letter, cycles] or a string of letters. With `here`, [from, to] in cycles, the rest is pale.
export function linePicture(steps, {here, label = '', total} = {}) {
  const runs = [];
  for (const letter of steps) { if (runs.at(-1)?.[0] === letter) runs.at(-1)[1]++; else runs.push([letter, 1]); }
  const all = total ?? steps.length;
  let at = 0, body = '';
  for (const [letter, count] of runs) {
    const pale = here && (at + count <= here[0] || at >= here[1]) ? ' is-pale' : '';
    if (STATES.some(state => state.letter === letter)) body += bar(letter, LEFT + WIDE * at / all, WIDE * count / all, 4, pale);
    at += count;
  }
  if (here) body += `<path class="cycles-here" d="M${n(LEFT + WIDE * here[0] / all)} 35v5H${n(LEFT + WIDE * Math.min(here[1], all) / all)}v-5"/>`;
  return svg(62, label, `${body}<text x="${LEFT}" y="57" class="s">cycle 0</text><text x="${WIDTH - LEFT}" y="57" text-anchor="end" class="s">${number(all)}</text>`);
}

// Which SM ran each block, and when: a bar for each block. A block that starts later stands in the
// first row that is free again. `at` is the cycle that the picture has come to.
export function blocksPicture({blocks, sms = 2, cycles}, {at, label = ''} = {}) {
  const lanes = Array.from({length: sms}, () => []), end = Math.max(cycles, ...blocks.map(block => block.end));
  for (const block of [...blocks].sort((a, b) => a.start - b.start || a.block - b.block)) {
    const own = lanes[block.sm], free = own.find(lane => lane.at(-1).end < block.start);
    if (free) free.push(block); else own.push([block]);
  }
  const most = Math.max(1, ...lanes.map(own => own.length)), high = most > 8 ? 12 : 20, x = cycle => LEFT + WIDE * cycle / end;
  let body = '', y = 0;
  lanes.forEach((own, sm) => {
    body += `<text x="${LEFT}" y="${y + 15}" class="t">SM ${sm + 1}</text>`;
    y += 21;
    for (const lane of own.length ? own : [[]]) {
      for (const {block, start, end: over} of lane) {
        const kind = at === undefined ? '' : start > at ? ' is-later' : over <= at ? ' is-over' : ' is-now', width = x(over) - x(start) - 1.5;
        body += `<rect x="${n(x(start))}" y="${y}" width="${n(width)}" height="${high - 2}" rx="3" class="cycles-block${kind}"/>`;
        if (high === 20 && width > 22) body += `<text x="${n(x(start) + 6)}" y="${y + 13.5}" class="cycles-name${kind}">${width > 74 ? `block ${block}` : block}</text>`;
      }
      y += high;
    }
    y += 6;
  });
  return svg(y + 16, label, `${body}<text x="${LEFT}" y="${y + 11}" class="s">cycle 0</text><text x="${WIDTH - LEFT}" y="${y + 11}" text-anchor="end" class="s">${number(cycles)}</text>`);
}

// The kernel of each launch, read from the program: when it starts them one after the other, or all in one
// loop. For any other program the list is empty.
export function kernelsOf(source, count) {
  // Without comments and without the kernels themselves.
  const code = source.replace(/#.*$/gm, '').replace(/^def .*(?:\n(?:[ \t].*|[ \t]*(?=\n)))*/gm, '');
  if (/^\s*(if|elif|else|while|def)\b/m.test(code)) return [];
  const found = [...code.matchAll(/^([ \t]*)(\w+)\[[^\]\n]*,[^\]\n]*\]\s*\(/gm)], names = found.map(([, , name]) => name);
  // Every start of a kernel must be one that was read here, and nothing else may look like one.
  const known = [...source.matchAll(/^def (\w+)/gm)].map(([, name]) => name), starts = [...code.matchAll(/\b(\w+)\s*\[/g)].filter(([, name]) => known.includes(name)).length;
  if (starts !== names.length || !names.every(name => known.includes(name))) return [];
  if (names.length === count) return names;
  const loop = found.length && found.every(([, indent]) => indent && indent === found[0][1]) && (code.match(/^\s*for\b/gm) ?? []).length === 1;
  return loop && count % names.length === 0 ? Array.from({length: count}, (_, i) => names[i % names.length]) : [];
}

// A few numbers side by side: `items` is a list of [name, value]. The shortest bar is the best one.
export function barsPicture(items, {unit = 'cycles', whole, label = ''} = {}) {
  const most = whole ?? Math.max(...items.map(([, value]) => value)), high = 44;
  return svg(items.length * high + 2, label, items.map(([name, value], i) => `<text x="${LEFT}" y="${i * high + 16}" class="t">${esc(name)}</text><text x="${WIDTH - LEFT}" y="${i * high + 16}" text-anchor="end" class="s">${number(value)} ${unit}</text>` +
    `<rect x="${LEFT}" y="${i * high + 22}" width="${n(Math.max(2, WIDE * value / most))}" height="14" rx="3" class="cycles-block"/>`).join(''));
}

// Two SMs, each with its L1 cache, the L2 cache below them, and the GPU's memory. `has` lists where
// the numbers of an array stand: 'memory', 'L2', and an SM's number for its L1. `way` is the way they
// go, as a list of [from, to] with the same names.
export function cachePicture({name = 'a', has = ['memory'], way = []}, label = '') {
  const at = {memory: [160, 226], L2: [160, 146], 0: [81, 58], 1: [239, 58]};
  const slot = (place, new_) => { const [x, y] = at[place], on = has.includes(place); return `<g class="cell${new_ ? ' is-new' : ''}"><rect x="${x - 34}" y="${y}" width="68" height="28" rx="4"${on ? '' : ' class="is-empty"'}/>${on ? `<text x="${x}" y="${y + 19}">${name}</text>` : ''}</g>`; };
  const sm = (k, x) => `<rect class="unit" x="${x}" y="8" width="146" height="88" rx="8"/><text class="t" x="${x + 10}" y="27">SM ${k + 1}</text><text class="s" x="${x + 73}" y="50" text-anchor="middle">L1 cache</text>`;
  const arrows = way.map(([from, to]) => { const [x, y] = at[from], [u, v] = at[to]; return `<path class="move is-on" d="M${x} ${y - 3}L${u} ${v + 33}" marker-end="url(#cache-tip)"/>`; }).join('');
  return `<svg class="gpu-map cache-map" viewBox="0 0 320 266" role="img" aria-label="${esc(label)}"><defs><marker id="cache-tip" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.2" markerHeight="4.2" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z"/></marker></defs>
<rect class="chip" x="1" y="1" width="318" height="190" rx="12"/>${sm(0, 8)}${sm(1, 166)}
<rect class="unit" x="8" y="138" width="304" height="44" rx="8"/><text class="t" x="18" y="165">L2 cache</text>
<rect class="memory" x="1" y="214" width="318" height="50" rx="10"/><text class="t" x="18" y="244">GPU memory</text>
${['memory', 'L2', 0, 1].map(place => slot(place, way.some(([, to]) => to === place))).join('')}${arrows}</svg>`;
}

// Step 3 of a lesson. `map.cycles` says what each place draws: a function of the place that gives HTML.
export function drawCycles(box, map) {
  return place => { box.innerHTML = map.cycles(place); };
}
