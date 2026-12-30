// SPDX-License-Identifier: MIT
const ROWS = '[1, 1, 0], [0, 1, 0], [1, 1, 1]', OTHER = '[0, 1, 1], [1, 1, 0], [0, 0, 0]', REST = '[1, 0, 1], [0, 0, 1], [1, 0, 0]', PTS = [3, 5, 8];
// The six scores, then the six places of the kept ones.
const results = first => {
  const scores = JSON.parse(`[${first}, ${REST}]`).map(row => row.reduce((sum, got, k) => sum + got * PTS[k], 0)), kept = scores.filter(n => n >= 10);
  return [...scores, ...kept, ...Array(6 - kept.length).fill(-1)];
};
const wanted = results(ROWS), row = numbers => `[${numbers.map(n => String(n).padStart(2)).join(' ')}]`;
const program = `from numba import cuda
import numpy as np

@cuda.jit
def score(right, pts, out):
    i = cuda.grid(1)
    s = 0
    # 1. Work out player i's score.

    out[i] = s

@cuda.jit
def keep(a, out):
    i = cuda.grid(1)
    if a[i] >= 10:
        p = 0
        # 2. Count the scores of 10
        # or more before place i.

        out[p] = a[i]

right = np.array([
  ${ROWS},
  ${REST}
])
pts = np.array([${PTS.join(', ')}])
right = cuda.to_device(right)
pts = cuda.to_device(pts)
zeros = np.zeros(6, np.int64)
scores = cuda.to_device(zeros)
score[1, 6](right, pts, scores)
marks = np.full(6, -1)
best = cuda.to_device(marks)
keep[1, 6](scores, best)
print(scores.copy_to_host())
print(best.copy_to_host())
`;
export default {
  id: 'best-scores', kind: 'task', title: 'The best scores of a quiz',
  objective: 'Work out the score of each player, and keep the best scores in order.',
  intro: '<p>Six players answered three questions of a quiz. Question 0 is worth 3 points, question 1 is worth 5 and question 2 is worth 8. Row <code>i</code> of the matrix <code>right</code> has a 1 for each question that player <code>i</code> got right, and a 0 for the others. Two kernels do the work: the first one works out each player’s score, and the second one keeps the scores of 10 or more.</p>',
  program,
  fix: {
    goal: `<p>The program is not finished. Write the two missing parts, so that:</p>
<ul>
<li>each player’s score adds up the points of the questions that the player got right</li>
<li>the scores of 10 or more stand side by side at the start of <code>best</code>, in the order of the players</li>
</ul>
<p>The other lines are right already.</p>`,
    program, wanted, lines: 2, shows: `${row(wanted.slice(0, 6))}\n${row(wanted.slice(6))}`,
    again: {find: new RegExp(ROWS.replace(/[[\]]/g, '\\$&')), put: OTHER, wanted: results(OTHER), words: 'The numbers are right, but the program is wrong for other answers. Let the first kernel work out each score from <code>right</code> and <code>pts</code>.'},
    // Says what is still wrong, from the numbers that the program printed.
    explain(got) {
      if (got.length !== 12) return 'The page looks for twelve numbers in Output: six scores, then the six places of <code>best</code>. Leave the last two lines as they are.';
      const scores = got.slice(0, 6), best = got.slice(6);
      if (scores.every(n => n === 0)) return 'Every score is 0. For each of the three questions, add its points to <code>s</code> when the player got it right.';
      if (String(scores) !== String(wanted.slice(0, 6))) return 'Some scores are not right yet. Player 0 got questions 0 and 1 right, so the score is 3 + 5, which is 8. Does your code add the points of all three questions?';
      if (best.filter(n => n !== -1).length === 1) return 'The scores are right, but only one place of <code>best</code> holds a score. Each kept score needs its own place: count the kept scores before place <code>i</code>.';
      return 'The scores are right, but the kept scores are not yet in their places. Count only the scores of 10 or more that stand before place <code>i</code>.';
    },
    solution: [['    # 1. Work out player i\'s score.\n\n', '    for k in range(3):\n        s += right[i, k] * pts[k]\n'],
      ['        # 2. Count the scores of 10\n        # or more before place i.\n\n', '        for j in range(i):\n            if a[j] >= 10:\n                p += 1\n']],
    pass: 'The first kernel multiplied a matrix with a list of points, and the second one kept the best scores in order. Many programs join small patterns like these.',
  },
  done: 'This was the last page of the chapter “Patterns that programs share”. You can pick values, work out running totals, keep values in order, and multiply matrices.',
};
