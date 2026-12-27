// SPDX-License-Identifier: MIT
import {rowsPicture} from '../threads.mjs';
const map = {arrays: [{name: 'a', values: [3, 1, 4, 2]}, {name: 'out', values: [0, 0, 0, 0]}], threads: 4, group: 'one block', shared: {name: 's', values: ['?', '?', '?', '?']}}, all = [0, 1, 2, 3];
const ONE = [3, 4, 5, 6], TWO = [3, 4, 8, 10];
// The picture shows the two rounds with other numbers, so that the answer stays open.
const rounds = rowsPicture([{name: 'start', values: [1, 1, 1, 1]}, {name: 'round 1', values: [1, 2, 2, 2]}, {name: 'round 2', values: [1, 2, 3, 4]}],
  {arrows: [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 2], [0, 2, 2], [0, 2, 3], [0, 3, 3], [1, 0, 0], [1, 1, 1], [1, 0, 2], [1, 1, 3], [1, 2, 2], [1, 3, 3]]},
  'Three rows of four numbers. The start is 1, 1, 1, 1. In round 1 each place adds the place to its left, which gives 1, 2, 2, 2. In round 2 each place adds the place two to its left, which gives 1, 2, 3, 4.');
export default {
  id: 'running-totals', title: 'Running totals in rounds',
  objective: 'Work out a running total for each place, in a few rounds.',
  topics: ['prefix sum', 'scan'],
  intro: `<p>A running total holds the sum of all values up to its place. For the values 3, 1 and 4 the running totals are 3, 4 and 8.</p>
<p>The threads of one block work them out in rounds. In round 1 each thread adds the value one place to its left. In round 2 each thread adds the sum that now stands two places to its left.</p>
<ul>
<li>The values stand in <code>s</code>, in shared memory, the small memory that the threads of one block share.</li>
<li>The call <code>cuda.threadIdx.x</code> gives a thread its number in the block.</li>
<li>Lines 10, 14 and 16 are barriers. The block waits there until all its threads have come.</li>
</ul>
<figure class="intro-picture">${rounds}
<figcaption>Two rounds turn four 1s into the running totals 1, 2, 3 and 4.</figcaption></figure>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def totals(a, out):
    s = cuda.shared.array(
        4, np.int64)
    t = cuda.threadIdx.x
    s[t] = a[t]
    cuda.syncthreads()
    v = s[t]
    if t >= 1:
        v += s[t - 1]
    cuda.syncthreads()
    s[t] = v
    cuda.syncthreads()
    if t >= 2:
        v += s[t - 2]
    out[t] = v

a = np.array([3, 1, 4, 2])
a = cuda.to_device(a)
zeros = np.zeros(4, np.int64)
out = cuda.to_device(zeros)
totals[1, 4](a, out)
print(out.copy_to_host())
`, look: [[11, 19], [21, 21]],
  question: 'The block works out the running totals of 3, 1, 4 and 2. What will Output show?',
  choices: {A: '[ 3  4  8 10]', B: '[3 4 5 6]', C: '[10 10 10 10]'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> After round 1, place 2 holds 1 + 4 and place 3 holds 4 + 2. Round 2 adds 3 to the first sum and 4 to the second.',
    B: '<strong>Not quite: it is A.</strong> These are the sums after round 1, where each place holds two values. Round 2 adds the sum two places to the left, so places 2 and 3 hold all their values.',
    C: '<strong>Not quite: it is A.</strong> Only the last place holds the sum of all four values. Each other place holds the sum up to itself.',
    '': '<strong>The answer is A.</strong> After round 1, place 2 holds 1 + 4 and place 3 holds 4 + 2. Round 2 adds 3 to the first sum and 4 to the second.',
  },
  mapIntro: 'Watch the four places of <code>s</code> in shared memory, round after round.',
  map,
  places: [
    {from: 6, to: 7, say: 'The block gets four places in shared memory. The question marks mean: nobody knows which numbers are there.'},
    {from: 9, to: 9, hold: [3, 1, 4, 2], reads: all.map(i => [i, 'a', i]), puts: all, shared: [3, 1, 4, 2], say: 'Each thread copies its value from <code>a</code> to its own place of <code>s</code>.'},
    {from: 10, to: 10, waits: all, shared: [3, 1, 4, 2], say: 'Round 1 reads the places of other threads. So the block waits until all four values are there.'},
    {from: 11, to: 13, hold: ONE, takes: [[0, 0], [1, 1], [1, 0], [2, 2], [2, 1], [3, 3], [3, 2]], shared: [3, 1, 4, 2], say: 'Round 1. Each thread takes its own value and adds the value one place to its left. Thread 0 has no place to its left.'},
    {from: 14, to: 14, waits: all, hold: ONE, shared: [3, 1, 4, 2], say: 'No thread may change <code>s</code> before all threads have read it. So the block waits.'},
    {from: 15, to: 15, hold: ONE, puts: all, shared: ONE, say: 'Each thread stores its sum in its own place of <code>s</code>.'},
    {from: 16, to: 16, waits: all, hold: ONE, shared: ONE, say: 'Round 2 reads these sums. So the block waits until all four are stored.'},
    {from: 17, to: 18, hold: TWO, takes: [[2, 0], [3, 1]], shared: ONE, say: 'Round 2. Threads 2 and 3 add the sum two places to their left: 5 + 3 is 8, and 6 + 4 is 10.'},
    {from: 19, to: 19, hold: TWO, stores: all.map(i => [i, 'out', i]), arrays: {out: TWO}, shared: ONE, say: 'Each thread stores its running total in <code>out</code>.'},
    {from: 26, to: 26, arrays: {out: TWO}, say: 'Output shows the four running totals.'},
  ],
  after: `<h3>Why do two rounds add up four values?</h3>
<p>After round 1, each place holds the sum of two values: its own one and the one to its left. Round 2 adds the sum of the two values before those. So each place holds up to four values.</p>
<p>Each round doubles how far a sum reaches. Eight values need three rounds, and a thousand values need ten.</p>
<p>The barrier in the middle of a round matters too. Without it, a thread could store its new sum while a neighbour still reads the old one.</p>
<p>Running totals are also called a <strong>prefix sum</strong> or a <strong>scan</strong>.</p>
<p class="takeaway"><strong>Remember:</strong> in each round, a thread adds the sum that stands twice as far to its left as in the round before.</p>`,
  tryIt: 'Change <code>a</code> to <code>[1, 2, 3, 4]</code>. Work out the running totals first, then run the program.',
  fix: {
    goal: 'This program adds up the rain of four days, in millimetres. For each day it should show the rain so far: [ 5  7 10 11]. The last two totals are wrong. Change one line.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def so_far(rain, out):
    s = cuda.shared.array(
        4, np.int64)
    t = cuda.threadIdx.x
    s[t] = rain[t]
    cuda.syncthreads()
    v = s[t]
    if t >= 1:
        v += s[t - 1]
    cuda.syncthreads()
    s[t] = v
    cuda.syncthreads()
    if t >= 2:
        v += s[t - 1]
    out[t] = v

rain = np.array([5, 2, 3, 1])
rain = cuda.to_device(rain)
zeros = np.zeros(4, np.int64)
out = cuda.to_device(zeros)
so_far[1, 4](rain, out)
print(out.copy_to_host())
`, wanted: '[ 5  7 10 11]',
    hints: ['Output shows 9 for the last day, but 5 + 2 + 3 + 1 is 11. Which days does this sum count twice, and which day does it leave out?', 'After round 1, each place holds the rain of two days. How far to the left must round 2 look, so that it adds two other days?'],
    solution: [['        v += s[t - 1]\n    out[t] = v', '        v += s[t - 2]\n    out[t] = v']],
    again: {find: /5, 2, 3, 1/, put: '4, 0, 6, 2', wanted: '[ 4  4 10 12]', words: 'Output shows the wanted totals, but the program is wrong for other days. Let the block add up the four values of <code>rain</code>.'},
    pass: 'Round 2 now adds the sum two places to the left. That sum holds two days that round 1 did not reach.',
  },
  done: 'You can work out running totals in a block, round by round.',
};
