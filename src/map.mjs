// SPDX-License-Identifier: MIT
// The picture of the CPU and the GPU. Each lesson shows parts of the same picture.
// A part has a name in data-part. A place in a lesson lists the parts to show, and the parts to mark.
import {drawThreads} from '../content/threads.mjs';
import {drawGpus} from '../content/gpus.mjs';
import {drawMemory, drawWarps} from '../content/memory.mjs';
import {drawBlock} from '../content/block-warps.mjs';
import {drawCycles} from '../content/cycles.mjs';
import {drawLayers} from '../content/layers.mjs';
import {drawTimeline} from '../content/timeline.mjs';

const cells = (x, y, w, h, count, values = []) => Array.from({length: count}, (_, i) =>
  `<g class="cell"><rect x="${x + i * w}" y="${y}" width="${w}" height="${h}"/><text x="${x + i * w + w / 2}" y="${y + h / 2 + 5}">${values[i] ?? 0}</text></g>`).join('');
const arrow = (name, path) => `<path class="move" data-part="${name}" d="${path}" marker-end="url(#tip)"/>`;
// Where the arrays and the code stand. Six places need narrower cells than four.
const LAYOUT = {
  4: {values: [17, 23], python: [127, 66], copy: [211, 23], out: [56, 34], code: [198, 104], radius: 13},
  // Two arrays on the GPU: `a` on the left is read, `out` on the right is written.
  two: {values: [17, 23], python: [127, 66], copy: [211, 23], a: [20, 27], out: [138, 27], code: [252, 52], radius: 12},
  6: {values: [17, 15], python: [113, 58], copy: [180, 21], out: [48, 30], code: [232, 76], radius: 12},
};

// `threads` run in each block. With two blocks, each SM gets one. `reads` holds the values of a second
// array that the kernel reads, and `host` is the name of the CPU's array.
function drawMap(box, {kernel, threads: size, blocks = 1, places = 4, reads, host = 'values'}) {
  const at = LAYOUT[reads ? 'two' : places], threads = size * blocks, over = ([x, width], i) => x + width * (i + .5);
  const middle = i => reads ? (over(at.a, i) + over(at.out, i)) / 2 : over(at.out, i);
  const centre = ([x, width], count = 1) => x + width * count / 2;
  const drop = threads > 1 ? 42 : 0, top = 244 + drop, firsts = blocks > 1 ? [52, 207] : [threads === 1 ? 68 : 148 - 16 * threads];
  const cores = (x, first) => Array.from({length: 32}, (_, i) => {
    const left = x + 10 + 16 * (i % 8), on = first && i < 8 && left >= first && left < first + 16 * size;
    return `<rect class="core${on ? ' is-busy' : ''}" x="${left}" y="${top + 29 + 17 * (i >> 3)}" width="13" height="13" rx="2.5"/>`;
  }).join('');
  const each = make => Array.from({length: threads}, (_, i) => make(i)).join('');
  box.innerHTML = `<svg class="gpu-map" viewBox="0 0 320 ${366 + drop}" role="img" aria-labelledby="map-title map-say">
<title id="map-title">The CPU with its memory above, the GPU with its memory and two groups of cores, called SM 0 and SM 1, below</title>
<defs><marker id="tip" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.2" markerHeight="4.2" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z"/></marker></defs>
<rect class="chip" x="1" y="1" width="318" height="98" rx="12"/><rect class="memory" x="9" y="29" width="302" height="62" rx="8"/>
<text class="h" x="11" y="21">CPU</text><text class="s" x="308" y="21" text-anchor="end">CPU memory</text>
<g data-part="values"><text class="c" x="17" y="47">${host}</text>${cells(at.values[0], 54, at.values[1], 28, places, reads)}</g>
<g data-part="python"><text class="s" x="${centre(at.python)}" y="47" text-anchor="middle">Python code</text><rect class="code" x="${at.python[0]}" y="54" width="${at.python[1]}" height="28" rx="5"/><text class="c on-code" x="${centre(at.python)}" y="73" text-anchor="middle">${kernel}</text></g>
<g data-part="copy"><text class="s" x="${places > 4 ? 306 : at.copy[0]}" y="47"${places > 4 ? ' text-anchor="end"' : ''}>the copy</text>${cells(at.copy[0], 54, at.copy[1], 28, places)}</g>
<rect class="chip" x="1" y="131" width="318" height="${234 + drop}" rx="12"/><rect class="memory" x="9" y="159" width="302" height="${reads ? 62 : 54}" rx="8"/>
<text class="h" x="11" y="151">GPU</text><text class="s" x="308" y="151" text-anchor="end">GPU memory</text>
${reads ? `<g data-part="a"><text class="c" x="20" y="175">a</text>${cells(20, 181, 27, 32, 4, reads)}</g>
<g data-part="out"><text class="c" x="138" y="175">out</text>${cells(138, 181, 27, 32, 4)}</g>
<g data-part="gpu-code"><text class="s" x="306" y="175" text-anchor="end">GPU code</text><rect class="code" x="252" y="181" width="52" height="32" rx="5"/><text class="c on-code" x="278" y="202" text-anchor="middle">${kernel}</text></g>`
    : `<g data-part="out"><text class="c" x="${at.out[0] - 8}" y="190" text-anchor="end">out</text>${cells(at.out[0], 168, at.out[1], 36, places)}</g>
<g data-part="gpu-code"><rect class="code" x="${at.code[0]}" y="165" width="${at.code[1]}" height="42" rx="5"/><text class="c on-code" x="${centre(at.code)}" y="183" text-anchor="middle">${kernel}</text><text class="on-code" x="${centre(at.code)}" y="200" text-anchor="middle">GPU code</text></g>`}
${arrow('to-gpu', `M${centre(at.values, places)} 85C${centre(at.values, places)} 126 ${reads ? '74 130 74 179' : '124 120 124 163'}`)}${arrow('send', `M${centre(at.python)} 85C${centre(at.python)} 122 ${at.code[0] + 9} 122 ${at.code[0] + 9} ${reads ? 179 : 161}`)}${arrow('to-cpu', `M${reads ? '192 181C192' : '158 165C158'} 120 ${centre(at.copy, places)} 130 ${centre(at.copy, places)} 87`)}
<g data-part="busy"><rect class="unit" x="10" y="${top}" width="146" height="106" rx="8"/><text class="t" x="20" y="${top + 19}">SM 0</text>${cores(10, firsts[0])}</g>
<g${blocks > 1 ? ' data-part="busy"' : ''}><rect class="unit" x="165" y="${top}" width="145" height="106" rx="8"/><text class="t" x="175" y="${top + 19}">SM 1</text>${cores(165, firsts[1])}</g>
${threads > 1 ? `<g data-part="threads"><text class="c" data-number x="${reads ? middle(0) - 20 : at.out[0] - 8}" y="256" text-anchor="end">i</text><text class="s" x="${middle(threads - 1) + 21}" y="256">threads</text>${blocks > 1 ? firsts.map((_, b) => `<rect class="block" x="${middle(b * size) - 14.5}" y="235.5" width="${at.out[1] * (size - 1) + 29}" height="31" rx="15.5"/><text class="s" x="${b ? 300 : 146}" y="${top + 19}" text-anchor="end">block ${b}</text>`).join('') : ''}${each(i =>
    `<g class="thread"><path class="thin" d="M${firsts[Math.floor(i / size)] + 6.5 + 16 * (i % size)} ${top + 29}V${top - 4}L${middle(i)} 264"/><circle cx="${middle(i)}" cy="251" r="${at.radius}"/><text class="number" data-number x="${middle(i)}" y="256">${i}</text></g>`)}</g>
<g data-part="store">${each(i => i >= places ? '' : `<path class="move is-on" d="M${middle(i)} 236L${over(at.out, i)} ${reads ? 216 : 208}" marker-end="url(#tip)"/>`)}</g>
${reads ? `<g data-part="read">${each(i => `<path class="move is-on" d="M${over(at.a, i)} 215L${middle(i) - 3} 236" marker-end="url(#tip)"/>`)}</g>` : ''}`
    : arrow('store', 'M74.5 270L74.5 209')}
</svg>`;
  const svg = box.firstElementChild;
  // `out` and `copy` hold the values to write in those cells. The places that the threads stored in are marked.
  return ({show, mark = [], out = Array(places).fill(0), numbers = false, active = threads}) => {
    // Threads from number `active` on do nothing at this line.
    for (const kind of ['.thread', '.core.is-busy']) svg.querySelectorAll(kind).forEach((part, i) => part.classList.toggle('is-idle', i >= active));
    for (const part of svg.querySelectorAll('[data-part]')) {
      part.classList.toggle('is-on', show.includes(part.dataset.part) || part.dataset.part === 'busy');
      part.classList.toggle('is-hot', mark.includes(part.dataset.part));
    }
    for (const name of ['a', 'out', 'copy']) svg.querySelectorAll(`[data-part="${name}"] .cell`).forEach((cell, i) => {
      if (name !== 'a') cell.lastElementChild.textContent = out[i];
      cell.classList.toggle('is-new', mark.includes(name + '-values') && i < threads);
    });
    for (const text of svg.querySelectorAll('[data-number]')) text.style.opacity = numbers ? 1 : 0;
  };
}

// Step 3 of a lesson: the marked line moves through the program, and the picture follows. The text
// for every place is in the page already, as a list. With scripts the picture takes its place.
// `now` is the place that shows. `changed` is called when it moves. What stands below the picture
// waits until the learner has been at the last place, so there is only one thing to read at a time.
// Those parts have the class map-later, and gpu.css hides them while `step` has the class is-walking. The learner can skip.
// A picture with `map.live` draws the learner's own run of the program in step 2, which `walk.live(run)` brings.
// Until then, and without a runtime, step 3 has the words of each place and says how to draw the picture.
// A place's `ran(run)` adds what the run measured to its words.
export const WAIT = 'Run the program in step 2, as given, to draw this picture from your run.';
// Without a runtime nothing can draw it.
export const NO_RUNTIME = 'Programs can’t run on this page yet, so this picture isn’t drawn. The words below explain it.';
export function mountWalk(box, {program, map, places}, step, {canRun = true} = {}) {
  const make = (tag, className, text = '') => Object.assign(document.createElement(tag), {className, textContent: text});
  // The code is as large as its longest line allows: 3 more characters for the number, each .6 em wide.
  // A lesson about one warp gives each thread a lane before the line numbers: 11 more characters.
  const widest = Math.max(...program.split('\n').map(line => line.length)) + (map.lanes ? 11 : 0);
  box.style.setProperty('--map-code', Math.max(20.4, (widest + 3) * .605).toFixed(2));
  const code = make('div', 'map-code'), picture = make('div', 'map-picture'), say = make('p', 'map-say'), controls = make('div', 'controls map-steps');
  const back = make('button', '', 'Back'), next = make('button', 'map-next', 'Next line'), count = make('span', 'small map-count');
  const skipLine = make('p', 'map-skip'), skip = make('button', 'lesson-quiet', 'Skip to the last line');
  code.setAttribute('role', 'group');
  code.setAttribute('aria-label', 'The program');
  const lanes = [], key = map.lanes ? make('p', 'lane-key') : null;
  program.trimEnd().split('\n').forEach((text, i) => {
    const row = make('div'), cells = map.lanes ? Array.from({length: map.threads}, (_, t) => { const cell = make('i'); cell.dataset.t = t; return cell; }) : [];
    if (map.lanes) {
      const gutter = make('span', 'lanes');
      gutter.setAttribute('aria-hidden', 'true');
      gutter.append(...cells);
      row.append(gutter);
    }
    lanes.push(cells);
    row.append(make('b', '', String(i + 1)), text);
    code.append(row);
  });
  if (key) {
    key.setAttribute('aria-hidden', 'true');
    // The key says what a dot means. Only a lesson in which some thread waits shows a dashed one.
    key.innerHTML = `<span><i class="lane-dot" data-t="2"></i>Thread 2 runs this line.</span>${places.some(place => place.waits?.length) ? '<span><i class="lane-dot is-waiting" data-t="2"></i>Thread 2 waits here.</span>' : ''}`;
  }
  say.id = 'map-say';
  say.setAttribute('aria-live', 'polite');
  // The text of every place, for paper, and for a learner who skipped the places.
  const words = box.querySelector('.map-list'), paper = words.cloneNode(true), all = make('details', 'map-all');
  paper.classList.add('map-paper');
  all.append(make('summary', '', 'What each line does'), words);
  all.hidden = true;
  back.type = next.type = skip.type = 'button';
  controls.append(back, next, count);
  skipLine.append(skip);
  box.className = map.lanes ? 'map has-lanes' : 'map';
  box.replaceChildren(code, ...key ? [key] : [], controls, picture, say, skipLine, all, paper);
  const shape = (map.timeline ? drawTimeline : map.cycles ? drawCycles : map.layers ? drawLayers : map.gpus ? drawGpus : map.sm ? drawBlock : map.memory ? drawMemory : map.warps ? drawWarps : map.arrays ? drawThreads : drawMap)(picture, map), walk = {changed() {}, ended() {}, now: places[0], go, wait(on) { through = !on; all.hidden = on; all.open = false; show(); },
    // The run stays on the box too: the browser tests compare step 3 with it.
    live(ran) { run = box.run = ran; go(at, true); }};
  const draw = place => {
    if (!map.live) return shape(place);
    if (run) return shape(place, run);
    picture.replaceChildren(make('p', 'map-wait', canRun ? WAIT : NO_RUNTIME));
  };
  let at = 0, through = false, run = null;
  function show() {
    step.classList.toggle('is-walking', !through);
    skipLine.hidden = through;
  }
  // `again` draws the same place with a new run, and moves nothing else.
  function go(to, again = false) {
    at = to;
    const now = walk.now = places[at];
    draw(now);
    // Each thread's dot stands at the line it runs, or dashed at the line where it waits.
    if (map.lanes) lanes.forEach((row, n) => row.forEach((cell, t) => {
      const line = now.at?.[t] ?? (now.hold ? now.from : 0);
      cell.className = line === n + 1 ? `lane-dot${now.waits?.includes(t) ? ' is-waiting' : ''}` : '';
    }));
    say.innerHTML = `<b>${now.from === now.to ? `Line ${now.from}` : `Lines ${now.from} to ${now.to}`}:</b> ${now.say}${run && now.ran ? ` ${now.ran(run)}` : ''}`;
    if (again) return;
    [...code.children].forEach((row, i) => row.classList.toggle('is-here', i + 1 >= now.from && i + 1 <= now.to));
    back.disabled = at === 0;
    next.textContent = at === places.length - 1 ? 'Show again' : now.more ? 'Next' : 'Next line';
    count.textContent = `${at + 1} of ${places.length}`;
    const first = !through && at === places.length - 1;
    through ||= first;
    show();
    walk.changed();
    if (first) walk.ended();
  }
  back.addEventListener('click', () => { go(at - 1); if (!at) next.focus(); });
  next.addEventListener('click', () => go((at + 1) % places.length));
  skip.addEventListener('click', () => { all.hidden = false; go(places.length - 1); all.firstChild.focus({preventScroll: true}); });
  go(0);
  return walk;
}
