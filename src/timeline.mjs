// SPDX-License-Identifier: MIT
// The modelled timeline of one run, as pictures below Output. A lesson asks for it with `timeline`:
// {intro, cards: [{picture, title, say}], shows}, and a program to mend with `fix.timeline`, which can
// also hold `most`: the program must take less time than that, in microseconds (check.mjs).
//   rows     the timeline: the CPU, the disk, the copies and the SMs, each a row of bars
//   vary     the total time for each value of one number, from model.vary in the program
//   waited   what the SMs did, and why they waited
//   copies   the copies between the CPU and the GPU, and how many were from pageable memory
//   engines  how long the CPU, the disk, the copies and the SMs each worked, as a share of the run
// `shows` holds the total that each card's head shows, which the browser tests check. The times are
// those of the runtime's model with declared numbers, not of a real machine.
import {barsOf, enginesPicture, time, timelinePicture, varyPicture, waitedPicture} from '../content/timeline.mjs';
import {same} from './counts.mjs';
export {time};

const bytes = count => count >= 1024 * 1024 ? `${(count / 1024 / 1024).toLocaleString('en', {maximumFractionDigits: 1})} MB` : count >= 1024 ? `${Math.round(count / 1024).toLocaleString('en')} KB` : `${count} bytes`;
const where = place => place === 'cpu' ? 'CPU' : `GPU ${place}`;
function copiesTable({links}) {
  if (!links.length) return '<p class="counts-note">No copy between the CPU and the GPU.</p>';
  return `<table class="counts-table"><tr><th>copies</th><th>from, to</th><th>bytes</th><th>pageable</th></tr>${links.map(l =>
    `<tr><td>${l.copies.toLocaleString('en')}</td><td>${where(l.from)} to ${where(l.to)}</td><td>${bytes(l.bytes)}</td><td>${l.pageable.toLocaleString('en')}</td></tr>`).join('')}</table>`;
}
const PICTURES = {
  rows: ({timeline}, card, words) => timelinePicture(barsOf(timeline), {label: words, keep: card.keep ?? []}),
  vary: ({timeline}, card, words) => timeline.vary ? varyPicture(timeline.vary, {label: words, unit: card.unit}) : '',
  waited: ({timeline}, card, words) => waitedPicture(timeline, words),
  engines: ({timeline}, card, words) => enginesPicture(timeline, {label: words, keep: card.keep ?? []}),
  copies: ({copies}) => copies ? copiesTable(copies) : '',
};
// The number in a card's head.
// A learner may take model.vary out of a program, or a run may have no copies: then the card has no head.
const head = ({timeline, copies}, card) => card.picture === 'copies' ? (copies ? `${copies.links.reduce((sum, l) => sum + l.copies, 0).toLocaleString('en')} copies` : '')
  : card.picture === 'vary' ? (timeline.vary ? `${timeline.vary.values.length} values` : '') : `${time(timeline.totalUs)} in the model`;

// The inside of the box, as HTML, or '' when the run has no timeline. `given` is the program that the
// lesson's words are about: the words are left out when the learner ran another one.
export function timelineHtml(spec, reply, source, given = source) {
  if (!spec || !reply?.timeline || reply.timeline.tooLong) return reply?.timeline?.tooLong ? '<p class="small">The program made more than 5,000 copies, launches, reads, events and waits, so the model drew no timeline.</p>' : '';
  const told = same(source, given);
  const cards = spec.cards.map(card => {
    const say = told ? card.say : '', title = told && card.title ? card.title : {rows: 'The timeline', vary: 'For each value', waited: 'What the SMs did', copies: 'The copies', engines: 'How busy each part was'}[card.picture];
    const total = head(reply, card), picture = PICTURES[card.picture](reply, card, `${title}: ${total}. ${say ?? ''}`);
    return picture && `<div class="counts-card"><p class="counts-head"><strong>${title}</strong> <span class="timeline-total">${total}</span></p>
${picture}${say ? `<p class="counts-say">${say}</p>` : ''}</div>`;
  }).join('\n');
  const note = told || !spec.cards.some(({say}) => say) ? '' : '<p class="small">You changed the example, so the notes under the pictures are left out. The times are those of the program you ran.</p>';
  return `<p class="small">${spec.intro ?? 'Times in the model, from the numbers the program set. They are not the times of a real machine.'}</p>${note}<div class="counts-grid">${cards}</div>`;
}
