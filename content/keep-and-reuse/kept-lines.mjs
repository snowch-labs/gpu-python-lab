// SPDX-License-Identifier: MIT
// For a program to mend in which one line should change: true when every other line of the program
// is still in the learner's program as it was. A learner may add lines, for example to print more.
export const keptLines = (program, changing) => source => {
  const have = new Set(source.split('\n').map(line => line.trimEnd()));
  return program.split('\n').map(line => line.trimEnd()).filter(line => line && !changing.includes(line)).every(line => have.has(line));
};
