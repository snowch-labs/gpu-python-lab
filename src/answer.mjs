// SPDX-License-Identifier: MIT
// What a wrong try leads to. No page code, so tests can use it.
export const TRIES = 3;

// The program to mend with the answer in it.
export const solved = ({program, solution}) => solution.reduce((text, [from, to]) => text.replace(from, () => to), program);
// The lines of the answer, each with its number in the program that was given, and the number of the
// last line that it replaces: [[7, 'the line', 7]]. Empty lines at the end of an answer keep the places of the lines below.
export const answerTo = ({program, solution}) => solution.map(([from, to]) => {
  const first = program.slice(0, program.indexOf(from)).split('\n').length;
  return [first, to.trimEnd(), first + from.split('\n').length - 1];
});

// The wrong tries of one program: {misses, tried}, with the program of the last one in `tried`.
// A program that has not changed since then, or since it was given, is no new try.
export function missed({misses = 0, tried}, source, given) {
  const same = source.trimEnd() === (tried ?? given).trimEnd();
  return same ? {misses, tried} : {misses: misses + 1, tried: source};
}
// The text of a Python error for a learner: where it is in their program, and what it says. The
// lines about the inside of Python and Numba are left out.
export function friendly(error, file = 'program.py') {
  const lines = error.trimEnd().split('\n'), place = lines.findLastIndex(line => line.includes(`File "${file}", line `));
  const number = place < 0 ? null : Number(/line (\d+)/.exec(lines[place])[1]);
  const last = lines.findLastIndex(line => /^[A-Za-z_.]*(Error|Exception|Interrupt)\b/.test(line));
  return {line: number, text: (last < 0 ? lines.at(-1) : lines[last]).trim()};
}
// A run that the runtime stopped because two uses of an array have nothing to order them: the
// lines of the first use and of the one that should wait for it, as {first, second}, or null for
// any other error. A message without the lines gives nulls.
export function missingWait(error) {
  if (!/^MissingWait\b/m.test(error)) return null;
  const [, first = null, second = null] = /^MissingWait: [^\n,]*, lines (\d+) and (\d+)/m.exec(error) ?? [];
  return {first: first && Number(first), second: second && Number(second)};
}
