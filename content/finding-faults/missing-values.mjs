// SPDX-License-Identifier: MIT
import {zerosAndMarks} from '../openings.mjs';
const A = [3, 0, 5, 2, 7, 4], NONE = Array(6).fill(-1), HALF = [6, 0, 10, 4, -1, -1];
const map = {arrays: [{name: 'a', values: A}, {name: 'out', values: NONE}], threads: 4, group: 'one block'}, all = [0, 1, 2, 3];
export default {
  id: 'missing-values', title: 'Find the missing values',
  objective: 'Mark the places of an array, so that a place with no result shows.',
  intro: `<p>A kernel can leave out a result without any error message. If the array was full of zeros, a missing result looks like a real 0.</p>
<p>So this program fills the array <code>out</code> with -1 first. A doubled number from <code>a</code> is never -1. If Output shows -1, no thread stored a result in that place.</p>
${zerosAndMarks}
<ul>
<li>Line 11: <code>np.full(6, -1)</code> makes an array with six places, and stores -1 in each.</li>
<li>Line 13 starts one block with four threads. Each thread doubles one number.</li>
</ul>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def double(a, out):
    i = cuda.grid(1)
    out[i] = 2 * a[i]

a = np.array([3, 0, 5, 2, 7, 4])
a = cuda.to_device(a)
marks = np.full(6, -1)
out = cuda.to_device(marks)
double[1, 4](a, out)
print(out.copy_to_host())
`, look: [[6, 7], [9, 9], [11, 11], [13, 13]],
  question: 'Four threads double six numbers. What will Output show?',
  choices: {A: '[ 6  0 10  4 14  8]', B: '[ 6  0 10  4 -1 -1]', C: '[ 6 -1 10  4 -1 -1]'}, right: 'B',
  why: {
    A: '<strong>Not quite: it is B.</strong> The program starts only four threads, and each thread stores one result. No thread works on the last two numbers.',
    B: '<strong>Yes, B.</strong> Four threads store four results. The last two places still hold the mark -1.',
    C: '<strong>Not quite: it is B.</strong> The 0 in the second place is a real result, because 2 * 0 is 0. Only the last two places have no result.',
    '': '<strong>The answer is B.</strong> Four threads store four results. The last two places still hold the mark -1.',
  },
  mapIntro: 'Watch which places of <code>out</code> get a result.',
  map,
  places: [
    {from: 11, to: 12, say: 'Every place of <code>out</code> starts with the mark -1.'},
    {from: 6, to: 6, hold: all, say: 'Four threads get the numbers 0 to 3. No thread has the number 4 or 5.'},
    {from: 7, to: 7, hold: HALF.slice(0, 4), reads: all.map(i => [i, 'a', i]), stores: all.map(i => [i, 'out', i]), arrays: {out: HALF}, say: 'Each thread doubles one number and stores the result over a mark.'},
    {from: 14, to: 14, arrays: {out: HALF}, say: 'Output shows the results. The two marks that are left show where a result is missing.'},
  ],
  after: `<h3>Why not start with zeros?</h3>
<p>With zeros, Output would show <code>[ 6  0 10  4  0  0]</code>. The first 0 is right and the other two are missing results, but all three look the same.</p>
<p>A good mark is a value that can never be a result. For prices or lengths that is -1. For temperatures it can be -999.</p>
<p class="takeaway"><strong>Remember:</strong> fill an array with a mark before the kernel runs. Then a missing result shows.</p>`,
  tryIt: 'Change <code>np.full(6, -1)</code> to <code>np.zeros(6, np.int64)</code>. Can you still see which results are missing?',
  fix: {
    goal: 'In a game, everyone with 50 points or more gets 10 extra points. The points of all others stay the same. Output should show [80 60 20 75], but one result is missing. Change one line.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def bonus(a, out):
    i = cuda.grid(1)
    if a[i] > 50:
        out[i] = a[i] + 10
    if a[i] < 50:
        out[i] = a[i]

points = np.array([70, 50, 20, 65])
a = cuda.to_device(points)
marks = np.full(4, -1)
out = cuda.to_device(marks)
bonus[1, 4](a, out)
print(out.copy_to_host())
`, wanted: '[80 60 20 75]',
    hints: ['Look at the place that still shows -1. How many points does this player have, and which of the two conditions is true for this number?', 'A player with exactly 50 points gets the extra points too. Which of the two conditions should be true for 50?'],
    solution: [['if a[i] > 50:', 'if a[i] >= 50:']],
    again: {find: /70, 50, 20, 65/, put: '50, 10, 49, 50', wanted: '[60 10 49 60]', words: 'Output shows the wanted points, but the program is wrong for other players. Let the kernel work out every result from <code>a</code>.'},
    pass: 'Now one of the two conditions is true for every number, so every thread stores a result.',
  },
  done: 'You can mark the places of an array, and find a result that no thread stored.',
};
