// SPDX-License-Identifier: MIT
// The cycles that the simulated GPU counted in one run, as pictures below Output. A lesson asks
// for them with `cycles`: {intro, cards: [{picture, launch, title, say}]}, and a program to mend
// with `fix.cycles`, which can also hold `most`: the launch must take fewer cycles (check.mjs).
//   share   where the cycles of the first warp went, as one bar and a list
//   turns   warps that share a scheduler, cycle by cycle, after the longest wait for memory
//   blocks  which SM ran each block, and when
//   bars    the cycles of some launches side by side: `launches` and their `names`
// These are cycles of the model GPU, not times of a real one.
import {STATES, barsPicture, blocksPicture, key, number, shareBar, turnsPicture} from '../content/cycles.mjs';
import {same} from './counts.mjs';
export {number};

// A run can carry the cycles of up to 64 launches. The box needs far fewer.
export const totalOf = launches => launches.reduce((sum, {cycles}) => sum + cycles, 0);
const countsOf = warp => Object.fromEntries(STATES.map(({letter, field}) => [letter, warp[field]]));
const add = counts => Object.values(counts).reduce((sum, value) => sum + value, 0);
// Warps with the same remainder share one of the four schedulers of an SM.
const sharing = ({timeline}) => {
  const block = Math.min(...timeline.map(row => row.block)), first = Math.min(...timeline.filter(row => row.block === block).map(row => row.warp));
  return timeline.filter(row => row.block === block && row.warp % 4 === first % 4).sort((a, b) => a.warp - b.warp);
};
// The cycle after the longest wait for memory of the first warp.
const afterMemory = steps => {
  let best = [0, 0];
  for (const found of steps.matchAll(/M+/g)) if (found[0].length > best[0]) best = [found[0].length, found.index + found[0].length];
  return best[1];
};
const firstWarp = ({warps}) => [...warps].sort((a, b) => a.block - b.block || a.warp - b.warp)[0];
// The kernel of each launch, when the program starts its launches one after the other and in no loop.
const kernelsOf = (source, count) => {
  const found = [...source.replace(/#.*$/gm, '').matchAll(/^(\w+)\[[^\]\n]*,[^\]\n]*\]\s*\(/gm)].map(([, name]) => name);
  return found.length === count ? found : [];
};
const PICTURES = {
  share(launch, spec, words, whole) {
    const found = firstWarp(launch);
    if (!found) return '';
    // A state with hardly any cycles, such as the fetch of the first instruction, would be a line with no box to see.
    const every = countsOf(found), counts = Object.fromEntries(Object.entries(every).filter(([letter, cycles]) => letter === 'I' || cycles > add(every) * .015));
    return shareBar(counts, {whole, label: words}) + key(counts);
  },
  turns(launch, {show = 32, most = 2}, words) {
    const rows = sharing(launch).slice(0, most), from = afterMemory(rows[0].steps);
    const cut = rows.map(({warp, steps}) => ({name: `warp ${warp}`, steps: steps.slice(from, from + show)})), seen = {};
    for (const letter of cut.map(({steps}) => steps).join('')) seen[letter] = 1;
    return turnsPicture(cut, {label: words, foot: `${show} cycles, one box for each`}) + key(seen, false);
  },
  blocks: (launch, spec, words) => blocksPicture(launch, {label: words}),
  bars: (launch, {launches: chosen, names}, words, whole, all, kernels) => barsPicture(chosen.filter(i => all[i]).map((i, k) => [kernels[i] ?? names?.[k] ?? `launch ${i + 1}`, all[i].cycles]), {label: words}),
};

// The inside of the box, as HTML, or '' when the run has no cycles. `given` is the program that the
// lesson's words are about: the words are left out when the learner ran another one. The titles for a
// program to mend must be true for any program, so it has no `given`.
export function cyclesHtml(spec, launches, source, given = source) {
  if (!spec || !launches?.length) return '';
  const told = same(source, given), kernels = kernelsOf(source, launches.length), widest = Math.max(...launches.flatMap(({warps}) => warps.slice(0, 1).map(warp => add(countsOf(warp)))));
  const cards = spec.cards.map(card => {
    const launch = launches[card.launch ?? card.launches?.[0] ?? 0];
    if (!launch) return '';
    const say = told ? card.say : '', title = card.title && (told || card.picture === 'bars') ? card.title : card.kernel && kernels[card.launch] ? kernels[card.launch] : `Launch ${(card.launch ?? 0) + 1}`;
    // A warp's own cycles, when it did not run as long as the launch.
    const own = card.picture === 'share' && launch.blockCount > 1;
    const total = `${number(own ? add(countsOf(firstWarp(launch))) : launch.cycles)} cycles`;
    const picture = PICTURES[card.picture](launch, card, `${title}: ${total}. ${say ?? ''}`, spec.cards.filter(({picture}) => picture === 'share').length > 1 ? widest : undefined, launches, kernels);
    return picture && `<div class="counts-card"><p class="counts-head"><strong>${title}</strong> ${card.picture === 'bars' ? '' : `<span class="cycles-total">${total}</span>`}</p>
${picture}${say ? `<p class="counts-say">${say}</p>` : ''}</div>`;
  }).join('\n');
  const note = told || !spec.cards.some(({say}) => say) ? '' : '<p class="small">You changed the example, so the notes under the pictures are left out. The cycles are those of the program you ran.</p>';
  return `${spec.intro ? `<p class="small">${spec.intro}</p>` : ''}${note}<div class="counts-grid">${cards}</div>`;
}
