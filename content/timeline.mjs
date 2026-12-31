// SPDX-License-Identifier: MIT
// Pictures of the modelled timeline, for step 3 of a lesson and for the box below Output
// (src/timeline.mjs). The runtime works out when each copy, kernel, read and piece of CPU work would
// have run, from declared numbers that a program can change. These are times IN THE MODEL, never
// those of a real machine: the words beside a picture say so.
//
// A row is one part of the machine that works: the CPU, the disk, the copies to the GPU, the copies
// back, and the SMs. A bar is one piece of work on it.
const WIDTH = 320, LEFT = 8, NAMES = 92, RIGHT = WIDTH - 8, HIGH = 30, BAR = 16;
// Words for a label: the tags of the lesson's HTML left out, until none is left, and the rest escaped.
export function esc(text) {
  let words = String(text), before;
  do { before = words; words = words.replace(/<[^<>]*>/g, ''); } while (words !== before);
  return words.replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'})[c]);
}
const n = x => Math.round(x * 100) / 100;
export const ROWS = [
  {row: 'cpu', name: 'CPU'},
  {row: 'disk', name: 'disk'},
  {row: 'in', name: 'to the GPU'},
  {row: 'out', name: 'back'},
  {row: 'sm', name: 'SMs'},
];
// A time in microseconds, as a learner reads it: 1,243 µs, 12.4 ms.
export function time(us) {
  if (us >= 10_000) return `${(us / 1000).toLocaleString('en', {maximumFractionDigits: 1})} ms`;
  if (us >= 1000) return `${(us / 1000).toLocaleString('en', {maximumFractionDigits: 2})} ms`;
  return `${Math.round(us).toLocaleString('en')} µs`;
}

// The bars of a timelineReport, row by row. A copy or read that the CPU worked on puts that work in
// the CPU's row too. prepare() is CPU work of its own.
export function barsOf(report) {
  const rows = Object.fromEntries(ROWS.map(({row}) => [row, []]));
  for (const op of report.ops ?? []) {
    if (op.cpuUs) rows.cpu.push([op.cpuUs[0], op.cpuUs[1], op.kind === 'read' ? 'disk' : 'copy']);
    if (op.kind === 'cpu') rows.cpu.push([op.startUs, op.endUs, 'cpu']);
    else if (op.kind === 'read') rows.disk.push([op.startUs, op.endUs, op.route === 'direct' ? 'direct' : 'disk']);
    else if (op.kind === 'copy') rows[op.direction].push([op.startUs, op.endUs, 'copy', op.stream]);
    else if (op.kind === 'kernel') rows.sm.push([op.startUs, op.endUs, 'kernel', op.stream]);
    // Pages of managed memory that move: to the GPU on the engine that copies to it, back on the other.
    else if (op.kind === 'migrate') rows[op.direction].push([op.startUs, op.endUs, 'migrate', op.stream]);
  }
  return rows;
}

// The timeline as rows of bars. `rows` is {cpu, disk, in, out, sm}, each a list of [start, end, kind,
// stream]; rows with no bars are left out, unless `keep` names them. `until` cuts the picture at a
// time: what comes later is pale. `total` is the time of the whole width.
export function timelinePicture(rows, {total, until = Infinity, keep = [], label = ''} = {}) {
  const shown = ROWS.filter(({row}) => rows[row]?.length || keep.includes(row));
  const end = total ?? Math.max(1, ...shown.flatMap(({row}) => rows[row].map(([, stop]) => stop)));
  const x = us => NAMES + (RIGHT - NAMES) * us / end, foot = shown.length * HIGH + 26;
  const body = shown.map(({row, name}, k) => {
    const y = k * HIGH + 6;
    const bars = rows[row].map(([start, stop, kind, stream]) => {
      const later = start >= until;
      return `<rect x="${n(x(start))}" y="${y}" width="${n(Math.max(1.2, x(stop) - x(start) - .6))}" height="${BAR}" rx="2" class="tl-${kind}${stream > 1 ? ' is-second' : ''}${later ? ' is-later' : ''}"/>`;
    }).join('');
    return `<text x="${LEFT}" y="${y + 13}" class="s">${name}</text><path class="tl-lane" d="M${NAMES} ${y + BAR + 4}H${RIGHT}"/>${bars}`;
  }).join('');
  const now = until < end ? `<path class="tl-now" d="M${n(x(until))} 2V${foot - 22}"/>` : '';
  return `<svg class="cycles-map timeline-map" viewBox="0 0 ${WIDTH} ${foot}" role="img" aria-label="${esc(label)}">${body}${now}
<text x="${NAMES}" y="${foot - 6}" class="s">0</text><text x="${RIGHT}" y="${foot - 6}" class="s" text-anchor="end">${time(end)}</text></svg>`;
}

// The total time for each value of one number: a line, with a dot at each value. `set` is the value
// that the program set, which gets a ring. `name` is the number's name in the model.
export function varyPicture({name, set, values}, {label = '', unit = ''} = {}) {
  const high = 150, top = 12, bottom = high - 30, left = 62, right = RIGHT - 6;
  const most = Math.max(...values.map(v => v.totalUs)), first = values[0].value, last = values.at(-1).value;
  const x = v => left + (right - left) * (v - first) / ((last - first) || 1), y = us => bottom - (bottom - top) * us / most;
  const points = values.map(v => `${n(x(v.value))} ${n(y(v.totalUs))}`).join('L');
  const dots = values.map(v => `<circle cx="${n(x(v.value))}" cy="${n(y(v.totalUs))}" r="${v.value === set ? 5 : 3}" class="${v.value === set ? 'tl-set' : 'tl-dot'}"/>`).join('');
  const show = v => String(Math.round(v * 100) / 100);
  return `<svg class="cycles-map timeline-map" viewBox="0 0 ${WIDTH} ${high + 22}" role="img" aria-label="${esc(label)}">
<path class="tl-lane" d="M${left} ${bottom}H${right}M${left} ${top}V${bottom}"/>
<text x="${left - 6}" y="${top + 10}" class="s" text-anchor="end">${time(most)}</text><text x="${left - 6}" y="${bottom}" class="s" text-anchor="end">0</text>
<path class="tl-line" d="M${points}"/>${dots}
<text x="${left}" y="${bottom + 20}" class="s">${show(first)}</text><text x="${right}" y="${bottom + 20}" class="s" text-anchor="end">${show(last)}</text>
<text x="${(left + right) / 2}" y="${high + 16}" class="s" text-anchor="middle">${esc(name)}${unit ? ` (${unit})` : ''}</text></svg>`;
}

// Why the SMs had nothing to do, as one bar: the work of the SMs, and each cause of a wait.
export const WAITS = [
  {key: 'busy', words: 'the SMs work'},
  {key: 'cpu', words: 'they wait for the CPU'},
  {key: 'disk', words: 'they wait for the disk'},
  {key: 'copy', words: 'they wait for a copy'},
  {key: 'wait', words: 'they wait for an event'},
];
export function waitedPicture(report, label = '') {
  const busy = report.engines.find(({engine}) => engine === 'SMs')?.busyUs ?? 0;
  const parts = {busy, ...report.gpuWaitedUs}, total = Object.values(parts).reduce((a, b) => a + b, 0) || 1;
  let left = LEFT;
  const bars = WAITS.filter(({key}) => parts[key] > total * .002).map(({key}) => {
    const width = (RIGHT - LEFT) * parts[key] / total, bar = `<rect x="${n(left)}" y="4" width="${n(Math.max(1.5, width - 1))}" height="22" class="tl-${key}"/>`;
    left += width;
    return bar;
  }).join('');
  const key = `<ul class="cycles-key">${WAITS.filter(({key}) => parts[key] > 0).map(({key, words}) =>
    `<li><i class="cycles-swatch tl-swatch-${key}"></i><span>${words}</span><b>${time(parts[key])}</b></li>`).join('')}</ul>`;
  return `<svg class="cycles-map timeline-map" viewBox="0 0 ${WIDTH} 30" role="img" aria-label="${esc(label)}">${bars}</svg>${key}`;
}

// How long each part of the machine worked in the whole run, as a share of it: one bar for each.
// The busiest one decides the time. `report` is a timelineReport, or {totalUs, engines} written down.
const ENGINES = [['cpu', 'CPU'], ['disk', 'disk'], ['to the GPU', 'to the GPU'], ['from the GPU', 'back'], ['SMs', 'SMs']];
export function enginesPicture({totalUs, engines = []}, {label = '', keep = []} = {}) {
  const busy = Object.fromEntries(engines.map(({engine, busyUs}) => [engine, busyUs]));
  const shown = ENGINES.filter(([engine, name]) => busy[engine] > 0 || keep.includes(name)), right = RIGHT - 44, total = totalUs || 1;
  const body = shown.map(([engine, name], k) => {
    const y = k * HIGH + 6, share = (busy[engine] ?? 0) / total, width = (right - NAMES) * share;
    return `<text x="${LEFT}" y="${y + 13}" class="s">${name}</text><rect x="${NAMES}" y="${y}" width="${n(right - NAMES)}" height="${BAR}" rx="2" class="tl-idle"/>`
      + `<rect x="${NAMES}" y="${y}" width="${n(Math.max(share ? 1.2 : 0, width))}" height="${BAR}" rx="2" class="tl-busy"/>`
      + `<text x="${RIGHT}" y="${y + 13}" class="s" text-anchor="end">${Math.round(share * 100)}%</text>`;
  }).join('');
  return `<svg class="cycles-map timeline-map" viewBox="0 0 ${WIDTH} ${shown.length * HIGH + 4}" role="img" aria-label="${esc(label)}">${body}</svg>`;
}

// Step 3 of a lesson. `map.timeline` is a function of the place, and of the learner's run with `map.live`, that gives HTML.
export function drawTimeline(box, map) {
  return (place, run) => { box.innerHTML = map.timeline(place, run); };
}

// What step 3 draws from a run of the model: its Output, its total time, the bars of each row, and the
// totals of model.vary. `compare` holds the runs of changed copies of the program (src/lesson.mjs).
export const runOf = ({output = '', timeline}) => ({output, total: timeline.totalUs, rows: barsOf(timeline), vary: timeline.vary ?? null, compare: {}});
// A program as a lesson changes it: each [old, new] once, as in fix.solution.
export function changed(source, change) {
  return change.reduce((text, [old, put]) => {
    if (!text.includes(old)) throw Error(`The program has no ${JSON.stringify(old)}`);
    return text.replace(old, () => put);
  }, source);
}

// The model's numbers as the runtime declares them (runtime-gpu, timeline.py). A goal in time is for
// the program with these numbers: a program that changes them could meet any goal.
export const MODEL = {link_gbps: 31.5, copy_cost_us: 10, pageable_gbps: 20, kernel_us: 20, clock_mhz: 1410, cpu_us_per_mb: 200, disk_gbps: 7, disk_latency_us: 100, fault_us: 20};
export const changedNumbers = model => Object.keys(MODEL).filter(name => model[name] !== MODEL[name]);
// Names in a sentence: a, b and c.
export const listed = names => names.length < 2 ? names.join('') : `${names.slice(0, -1).join(', ')} and ${names.at(-1)}`;

// What a goal keeps, counted in the operations of the run: copies to and from the GPU, launches,
// calls of model.prepare, the bytes of CPU work, of copies to the GPU and of reads from the disk, and
// the pages of managed memory that moved to the GPU.
// A number is exact. {min} is a least. The result is a timeline `refuse`: what is wrong, or ''.
const KEPT = {
  in: [['copy', 'copies'], ' to the GPU', ops => ops.filter(op => op.kind === 'copy' && op.direction === 'in').length],
  out: [['copy', 'copies'], ' from the GPU', ops => ops.filter(op => op.kind === 'copy' && op.direction === 'out').length],
  kernel: [['launch', 'launches'], '', ops => ops.filter(op => op.kind === 'kernel').length],
  cpu: [['call', 'calls'], ' of <code>model.prepare</code>', ops => ops.filter(op => op.kind === 'cpu').length],
  cpuBytes: [['byte', 'bytes'], ' of CPU work', ops => ops.filter(op => op.kind === 'cpu').reduce((sum, op) => sum + op.bytes, 0)],
  inBytes: [['byte', 'bytes'], ' copied to the GPU', ops => ops.filter(op => op.kind === 'copy' && op.direction === 'in').reduce((sum, op) => sum + op.bytes, 0)],
  readBytes: [['byte', 'bytes'], ' read from the disk', ops => ops.filter(op => op.kind === 'read').reduce((sum, op) => sum + op.bytes, 0)],
  pagesIn: [['page', 'pages'], ' of managed memory moved to the GPU', ops => ops.filter(op => op.kind === 'migrate' && op.direction === 'in').reduce((sum, op) => sum + op.pages, 0)],
};
export function keep(rules) {
  return (source, reply) => {
    const ops = reply?.timeline?.ops ?? [], show = n => n.toLocaleString('en');
    for (const [key, want] of Object.entries(rules)) {
      const [[one, many], rest, count] = KEPT[key], got = count(ops), n = typeof want === 'number' ? want : want.min;
      if (typeof want === 'number' ? got !== want : got < want.min)
        return `The goal ${typeof want === 'number' ? 'asks for' : 'needs at least'} ${show(n)} ${n === 1 ? one : many}${rest}, and this run has ${show(got)}.`;
    }
    return '';
  };
}
