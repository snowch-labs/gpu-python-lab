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
    // For the pictures: the first warp that ran each line, one step of it.
    for (const warp of counts.warps) {
      for (const [line, six] of Object.entries(warp.lines)) {
        if (!firstWarp.has(Number(line))) firstWarp.set(Number(line), Object.fromEntries(SIX.map((key, n) => [key, six[n]])));
      }
    }
  }
  return {lines, firstWarp};
}

// 32 threads on top; below them one box for each request, under the threads whose values it brings.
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

// The inside of the box, as HTML, or '' when the run has no counts.
export function countsHtml(spec, launches, source) {
  if (!spec || !launches?.length) return '';
  const {lines, firstWarp} = addUp(launches), text = source.split('\n');
  const kernelOf = line => {
    for (let n = line - 1; n >= 0; n--) { const def = /^def\s+(\w+)/.exec(text[n]); if (def) return def[1]; }
    return '';
  };
  const cards = (spec.cards ?? []).map(({line, say}) => {
    const one = firstWarp.get(line), requests = one && one.warpSteps ? Math.round(one.requests / one.warpSteps) : 0;
    return `<div class="counts-card"><p class="counts-head"><strong>Line ${line}</strong> <code>${esc(text[line - 1]?.trim() ?? '')}</code> <span class="counts-kernel">in ${esc(kernelOf(line))}</span></p>
${strip(requests, say.replace(/<[^>]+>/g, ''))}<p class="counts-say">${say}</p></div>`;
  }).join('\n');
  const columns = spec.columns ?? ['requests'];
  // Only lines inside a kernel: the setup on the decorator and def lines is left out.
  const rows = [...lines.keys()].sort((a, b) => a - b).filter(line => !/^\s*(@|def\s)/.test(text[line - 1] ?? ''));
  const table = `<table class="counts-table"><thead><tr><th>Line</th><th>Code</th>${columns.map(key => `<th>${COLUMNS[key]}</th>`).join('')}</tr></thead><tbody>
${rows.map(line => `<tr><td>${line}</td><td><code>${esc(text[line - 1]?.trim() ?? '')}</code></td>${columns.map(key => `<td>${lines.get(line)[key]}</td>`).join('')}</tr>`).join('\n')}
</tbody></table>`;
  return `${spec.intro ? `<p class="small">${spec.intro}</p>` : ''}${cards ? `<div class="counts-grid">${cards}</div>` : ''}
<details${spec.open ? ' open' : ''}><summary>${esc(spec.summary ?? `${COLUMNS[columns[0]]} of each line of the kernels`)}</summary>${table}</details>`;
}
