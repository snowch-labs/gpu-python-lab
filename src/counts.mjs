// SPDX-License-Identifier: MIT
// What the simulated GPU counted in one run: pictures of chosen lines, then a table of every line
// of the kernels. A lesson asks for it with `counts`: {cards: [{line, say}], columns: [...]}.
// The table shows only the columns that the lesson has explained. These are counts in this model
// GPU, not times.

export const COLUMNS = {
  requests: 'Requests',
  active: 'Threads at work',
  idle: 'Threads waiting',
  warpSteps: 'Warp steps',
};
const SIX = ['warpSteps', 'active', 'idle', 'off', 'requests', 'cacheLines'];
const esc = text => String(text).replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'})[c]);

// Every line over all launches: the sum of each count.
export function addUp(launches) {
  const lines = new Map(), firstWarp = new Map();
  for (const counts of launches) {
    for (const row of counts.lines) {
      const sum = lines.get(row.line) ?? Object.fromEntries(SIX.map(key => [key, 0]));
      for (const key of SIX) sum[key] += row[key];
      lines.set(row.line, sum);
    }
    // For the pictures: what the first warp that ran each line counted there.
    for (const warp of counts.warps) {
      for (const [line, six] of Object.entries(warp.lines)) {
        if (!firstWarp.has(Number(line))) firstWarp.set(Number(line), Object.fromEntries(SIX.map((key, n) => [key, six[n]])));
      }
    }
  }
  return {lines, firstWarp};
}

// 32 threads on top; below them one box for each request, spread evenly along the warp. The boxes
// show how many requests there are, not which threads each one serves.
export function strip(requests, label) {
  const step = 9.5, x0 = 8, w = 32 * step, shown = Math.max(0, Math.min(32, requests));
  let svg = `<svg class="counts-strip" viewBox="0 0 ${w + 16} 92" role="img" aria-label="${esc(label)}">`;
  for (let t = 0; t < 32; t++) svg += `<circle cx="${x0 + step * t + step / 2}" cy="14" r="3.6" class="counts-thread"/>`;
  svg += `<text x="${x0}" y="38" class="counts-small">32 threads of one warp</text>`;
  if (shown) {
    const size = 32 / shown;
    for (let g = 0; g < shown; g++) svg += `<rect x="${x0 + g * size * step + 1}" y="48" width="${Math.max(1, size * step - 2)}" height="16" rx="3" class="counts-request"/>`;
  }
  svg += `<text x="${x0}" y="84" class="counts-big">${requests} ${requests === 1 ? 'request' : 'requests'}</text></svg>`;
  return svg;
}

// Each warp that ran a line, as 32 lanes: threads at work, threads waiting, and lanes without a thread.
export function warpsStrip(counts, line, label) {
  const warps = counts.warps.filter(warp => warp.lines[line]).map(warp => {
    const [steps, active, idle] = warp.lines[line];
    return {warp: warp.warp, steps, active: Math.round(active / steps), idle: Math.round(idle / steps)};
  });
  const cell = 9.5, x0 = 8, rowH = 18, top = 6, total = warps.reduce((sum, w) => sum + w.steps, 0);
  let svg = `<svg class="counts-strip" viewBox="0 0 ${32 * cell + 16} ${top + warps.length * rowH + 30}" role="img" aria-label="${esc(label)}">`;
  warps.forEach((w, r) => {
    for (let lane = 0; lane < 32; lane++) {
      const kind = lane < w.active ? 'counts-request' : lane < w.active + w.idle ? 'counts-thread' : 'counts-empty';
      svg += `<rect x="${x0 + lane * cell + 1}" y="${top + r * rowH}" width="${cell - 2}" height="12" rx="2" class="${kind}"/>`;
    }
  });
  svg += `<text x="${x0}" y="${top + warps.length * rowH + 20}" class="counts-big">${total} warp ${total === 1 ? 'step' : 'steps'}</text></svg>`;
  return svg;
}

// The inside of the box, as HTML, or '' when the run has no counts. `given` is the program that the
// lesson's words are about: when the learner ran another one, the words and the names of the launches
// are left out, so that no text says other numbers than the pictures.
// Only spaces at the ends of lines, and blank lines at the end, are left out: a blank line more or
// less anywhere above moves the line numbers.
export const same = (a, b) => a.replace(/[ \t]+$/gm, '').trimEnd() === b.replace(/[ \t]+$/gm, '').trimEnd();
export function countsHtml(spec, launches, source, given = source) {
  if (!spec || !launches?.length) return '';
  const {lines, firstWarp} = addUp(launches), text = source.split('\n'), told = same(source, given);
  const note = told ? '' : '<p class="small">You changed the example, so the notes under the pictures are left out. The counts are those of the program you ran.</p>';
  const kernelOf = line => {
    for (let n = line - 1; n >= 0; n--) { const def = /^def\s+(\w+)/.exec(text[n]); if (def) return def[1]; }
    return '';
  };
  const cards = (spec.cards ?? []).map(({line, say: words, launch, picture, title}) => {
    const say = told ? words : '';
    // After a change, a card is named by its launch where the lesson compares launches, else by its line.
    if (!told) words = title = spec.launches ? `Launch ${(launch ?? 0) + 1}` : `Line ${line}`;
    words = words.replace(/<[^>]+>/g, '');
    if (picture === 'warps') {
      const counts = launches[launch ?? 0];
      return counts ? `<div class="counts-card"><p class="counts-head"><strong>${title ?? `Line ${line}`}</strong></p>
${warpsStrip(counts, line, words)}${say ? `<p class="counts-say">${say}</p>` : ''}</div>` : '';
    }
    const requests = firstWarp.get(line)?.requests ?? 0;
    return `<div class="counts-card"><p class="counts-head"><strong>Line ${line}</strong> <code>${esc(text[line - 1]?.trim() ?? '')}</code> <span class="counts-kernel">in ${esc(kernelOf(line))}</span></p>
${strip(requests, words)}${say ? `<p class="counts-say">${say}</p>` : ''}</div>`;
  }).join('\n');
  const columns = spec.columns ?? ['requests'];
  // Only lines inside a kernel: the setup on the decorator and def lines is left out.
  const rows = [...lines.keys()].sort((a, b) => a - b).filter(line => !/^\s*(@|def\s)/.test(text[line - 1] ?? ''));
  if (spec.launches) {
    // One row for each launch of one line, named as the lesson names them.
    const byLaunch = `<table class="counts-table"><thead><tr><th>Launch</th>${columns.map(key => `<th>${COLUMNS[key]}</th>`).join('')}</tr></thead><tbody>
${spec.launches.map((name, n) => { name = told ? name : `Launch ${n + 1}`; const row = launches[n]?.lines.find(r => r.line === spec.line); return row ? `<tr><td><code>${esc(name)}</code></td>${columns.map(key => `<td>${row[key]}</td>`).join('')}</tr>` : ''; }).join('\n')}
</tbody></table>`;
    return `${spec.intro ? `<p class="small">${spec.intro}</p>` : ''}${note}${cards ? `<div class="counts-grid">${cards}</div>` : ''}
<details${spec.open ? ' open' : ''}><summary>${esc(spec.summary)}</summary>${byLaunch}</details>`;
  }
  const table = `<table class="counts-table"><thead><tr><th>Line</th><th>Code</th>${columns.map(key => `<th>${COLUMNS[key]}</th>`).join('')}</tr></thead><tbody>
${rows.map(line => `<tr><td>${line}</td><td><code>${esc(text[line - 1]?.trim() ?? '')}</code></td>${columns.map(key => `<td>${lines.get(line)[key]}</td>`).join('')}</tr>`).join('\n')}
</tbody></table>`;
  return `${spec.intro ? `<p class="small">${spec.intro}</p>` : ''}${note}${cards ? `<div class="counts-grid">${cards}</div>` : ''}
<details${spec.open ? ' open' : ''}><summary>${esc(spec.summary ?? `${COLUMNS[columns[0]]} of each line of the kernels`)}</summary>${table}</details>`;
}
