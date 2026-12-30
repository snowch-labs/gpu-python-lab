// SPDX-License-Identifier: MIT
// Whether a mended program is right. ask(source) runs a program. The check runs the learner's
// program, and then the same program with other numbers, so that a printed answer does not pass.
// It gives {pass, head, text, reply}. No page code, so tests can use it.
import {friendly, missingWait} from './answer.mjs';
import {numbersIn} from './picture.mjs';
import {number, totalOf} from './cycles.mjs';
import {time} from './timeline.mjs';
import {changedNumbers, listed} from '../content/timeline.mjs';
import {outsideShared} from '../content/shared-places.mjs';

const RIGHT = 'Yes, that is it.', WRONG = 'Not yet.';
// The program with the threads of its launch in one block. A block has room for 1024 threads,
// and no program of the course needs more. Python works the number out, also from names.
const PART = '((?:[^,()\\[\\]\\n]|\\([^,()\\n]*\\))+)';
export const inOneBlock = source => source.replace(new RegExp(`^(\\w+)\\[${PART},${PART}\\](?= *\\()`, 'm'),
  (all, name, blocks, threads) => blocks.trim() === '1' ? all : `${name}[1, min(1024, (${blocks.trim()}) * (${threads.trim()}))]`);
// What is wrong with a program that the page does not run, as a verdict of `check`, or null.
export function early(source) {
  const text = outsideShared(source);
  return text ? {pass: false, head: WRONG, text} : null;
}
// The hint for a run with a missing wait, from the two lines that the runtime names.
export function waitHint({first, second}) {
  const head = 'The program ran to its end, but the runtime found a missing wait, not an error in Python.', tail = 'Output has the whole message.';
  const real = 'On a real machine the two may run at the same time, so the result may be wrong on some runs.';
  if (!first) return `${head} Two uses of one array have nothing to order them. On a real machine they may run at the same time, so the result may be wrong on some runs. Add a wait between them. ${tail}`;
  if (first === second) return `${head} Line ${first} uses the same array in two turns of the loop, and nothing makes the later turn wait for the earlier one. ${real} Add a wait between the turns, or give each stream an array of its own. ${tail}`;
  return `${head} Lines ${first} and ${second} use the same array, and nothing makes line ${second} wait for line ${first}. ${real} Add a wait so that line ${second} starts only after line ${first} has ended. ${tail}`;
}
export async function check({fix, isTask}, source, ask, tries = 0) {
  // With `lines` only the last lines of Output count, so a learner can print more above them to look at.
  const shown = output => fix.lines ? output.trim().split('\n').slice(-fix.lines).join('\n') : output;
  const reply = await ask(source), no = text => ({pass: false, head: WRONG, text, reply});
  const got = isTask ? numbersIn(shown(reply.output)) : shown(reply.output).trim(), same = (a, b) => String(a) === String(b);
  if (reply.problem) return no(reply.problem);
  if (reply.late) return no('The program ran for 20 seconds and did not end, so it was stopped. Look for a loop that never ends.');
  const refused = fix.refuse?.(source);
  if (refused) return no(refused);
  // The program ran to its end, and the runtime found streams or the CPU using an array with nothing to order them.
  const waits = reply.error && missingWait(reply.error);
  if (waits) return no(waitHint(waits));
  if (reply.error) {
    const {line} = friendly(reply.error);
    return no(`Python stopped with an error${line ? ` at line ${line}` : ''}. The error message is in Output.`);
  }
  if (!same(got, fix.wanted)) return no(isTask ? fix.explain(got) : fix.hints[Math.min(tries, fix.hints.length - 1)]);
  // A comparison: the launches say whether it is a fair one.
  const unfair = fix.cycles?.judge?.(reply.cycles ?? [], source);
  if (unfair) return no(unfair);
  // Output is right, but the launches may take too many cycles. Then the hints say where to look.
  if (fix.cycles?.most) {
    const took = totalOf(reply.cycles ?? []), {most} = fix.cycles;
    if (!took) return no('No launch was counted. The kernel should do the work.');
    if (took >= most) {
      // A list of hints, or a function that says from the launches what holds this program back.
      const {hints} = fix.cycles, hint = typeof hints === 'function' ? hints(reply.cycles, tries) : hints[Math.min(tries, hints.length - 1)];
      return no(`Output is right, but the program takes ${number(took)} cycles in this model GPU. The goal is fewer than ${number(most)}. ${hint}`);
    }
    const fault = fix.cycles.refuse?.(source);
    if (fault) return no(`The launch is fast enough now. ${fault}`);
  }
  // Output is right, but the program may take too long in the modelled timeline.
  if (fix.timeline?.most) {
    const took = reply.timeline?.totalUs;
    if (took === undefined) return no(reply.timeline?.tooLong ? 'The program made more than 5,000 copies, launches, reads, events and waits, so the model drew no timeline.' : 'The program made no timeline.');
    // The goal is for the model as the lesson gives it. Changing its numbers would meet any goal.
    // A runtime that does not say which numbers it used cannot show that the goal was met.
    if (!reply.timeline.model) return no('The runtime did not say which numbers its model used, so the page cannot check the goal. The course needs a newer runtime.');
    const changed = changedNumbers(reply.timeline.model);
    if (changed.length) return no(`The program changes the model’s ${listed(changed.map(name => `<code>${name}</code>`))}. The goal is for the model as it is, so leave its numbers and change the program.`);
    if (took >= fix.timeline.most) {
      const {hints} = fix.timeline, hint = typeof hints === 'function' ? hints(reply.timeline, tries) : hints[Math.min(tries, hints.length - 1)];
      return no(`Output is right, but the program takes ${time(took)} in the model. The goal is less than ${time(fix.timeline.most)}. ${hint}`);
    }
    const fault = fix.timeline.refuse?.(source, reply);
    if (fault) return no(`The program is fast enough now. ${fault}`);
  }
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
