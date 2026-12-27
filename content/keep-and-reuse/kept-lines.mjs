// SPDX-License-Identifier: MIT
// For a program to mend in which one line should change: true when every other line of the program
// is still in the learner's program as it was, and the learner's program has no more lines than it.
// So the one line changes, and no line is added next to it. Lines that hold only a comment do not
// count, so a learner may keep the old line as a comment. When the line to change is a comment, it
// may become a line of code.
export const keptLines = (program, changing) => source => {
  const comment = line => /^\s*#/.test(line), lines = text => text.split('\n').map(line => line.trimEnd()).filter(line => line && !comment(line)), have = new Set(lines(source));
  // A comment that should change into a line of code makes room for that line.
  const room = lines(program).length + changing.filter(comment).length;
  return lines(source).length <= room && lines(program).filter(line => !changing.includes(line)).every(line => have.has(line));
};
