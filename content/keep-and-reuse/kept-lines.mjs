// SPDX-License-Identifier: MIT
// For a program to mend in which one line should change: true when every other line of the program
// is still in the learner's program as it was, and the learner's program has no more lines than it.
// So the one line changes, and no line is added next to it.
export const keptLines = (program, changing) => source => {
  const lines = text => text.split('\n').map(line => line.trimEnd()).filter(Boolean), have = new Set(lines(source));
  return lines(source).length <= lines(program).length && lines(program).filter(line => !changing.includes(line)).every(line => have.has(line));
};
