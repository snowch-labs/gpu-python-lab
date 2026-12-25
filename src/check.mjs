// SPDX-License-Identifier: MIT
// Whether a mended program is right. ask(source) runs a program. The check runs the learner's
// program, and then the same program with other numbers, so that a printed answer does not pass.
// It gives {pass, head, text, reply}. No page code, so tests can use it.
import {friendly} from './answer.mjs';
import {numbersIn} from './picture.mjs';

const RIGHT = 'Yes, that is it.', WRONG = 'Not yet.';
// The program with the threads of its launch in one block. A block has room for 1024 threads,
// and no program of the course needs more. Python works the number out, also from names.
const PART = '((?:[^,()\\[\\]\\n]|\\([^,()\\n]*\\))+)';
export const inOneBlock = source => source.replace(new RegExp(`^(\\w+)\\[${PART},${PART}\\](?= *\\()`, 'm'),
  (all, name, blocks, threads) => blocks.trim() === '1' ? all : `${name}[1, min(1024, (${blocks.trim()}) * (${threads.trim()}))]`);
export async function check({fix, isTask}, source, ask, tries = 0) {
  // With `lines` only the last lines of Output count, so a learner can print more above them to look at.
  const shown = output => fix.lines ? output.trim().split('\n').slice(-fix.lines).join('\n') : output;
  const reply = await ask(source), no = text => ({pass: false, head: WRONG, text, reply});
  const got = isTask ? numbersIn(shown(reply.output)) : shown(reply.output).trim(), same = (a, b) => String(a) === String(b);
  if (reply.problem) return no(reply.problem);
  if (reply.late) return no('The program ran for 20 seconds and did not end, so it was stopped. Look for a loop that never ends.');
  const refused = fix.refuse?.(source);
  if (refused) return no(refused);
  if (reply.error) {
    const {line} = friendly(reply.error);
    return no(`Python stopped with an error${line ? ` at line ${line}` : ''}. The error message is in Output.`);
  }
  if (!same(got, fix.wanted)) return no(isTask ? fix.explain(got) : fix.hints[Math.min(tries, fix.hints.length - 1)]);
  // The simulated GPU runs blocks one after another, so a race between blocks does not show.
  // With all threads in one block it does.
  const together = inOneBlock(source);
  if (fix.race && together !== source) {
    const other = await ask(together);
    if (other.problem) return no(other.problem);
    if (other.error || !same(isTask ? numbersIn(shown(other.output)) : shown(other.output).trim(), got)) return no(fix.race);
  }
  const {find, put, wanted, words} = fix.again;
  if (find.test(source)) {
    const other = await ask(source.replace(find, put));
    if (other.problem) return no(other.problem);
    if (other.error || !same(isTask ? numbersIn(shown(other.output)) : shown(other.output).trim(), wanted)) return no(words);
  }
  return {pass: true, head: RIGHT, text: fix.pass, reply};
}
