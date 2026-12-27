// SPDX-License-Identifier: MIT
// For a program to mend in which one line should change: true when every other line of the program
// is still in the learner's program as it was, and the learner's program has no more lines than it.
// So the one line changes, and no line is added next to it. Lines that hold only a comment do not
// count, so a learner may keep the old line as a comment.
export const keptLines = (program, changing) => source => {
  const lines = text => text.split('\n').map(line => line.trimEnd()).filter(line => line && !/^\s*#/.test(line)), have = new Set(lines(source));
  return lines(source).length <= lines(program).length && lines(program).filter(line => !changing.includes(line)).every(line => have.has(line));
};
