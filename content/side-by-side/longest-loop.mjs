// SPDX-License-Identifier: MIT
import {warpPicture} from '../threads.mjs';
const JOBS = [1, 5, 2, 0], map = {arrays: [{name: 'rounds', values: JOBS}, {name: 'busy', values: [0, 0, 0, 0, 0]}], threads: 4, group: 'one warp'};
export default {
  id: 'longest-loop', title: 'Wait for the longest loop',
  objective: 'See why threads with little work wait for the thread with the most work.',
  // The picture shows the rounds of each thread. How many threads work in each round is the question.
  intro: `<p>The four threads of this program are one warp, a group of threads that run the same line at the same time. They run on one SM, short for streaming multiprocessor, which is a group of cores. Each thread runs a loop, but they do not all have the same number of rounds. The array <code>rounds</code> says how many: 1 for thread 0, 5 for thread 1, 2 for thread 2, and none for thread 3.</p>
<ul>
<li>Line 7: in the first round <code>n</code> is 0, in the second round it is 1, and so on.</li>
<li>Line 8: each thread that is still in its loop adds 1 to place <code>n</code> of <code>busy</code>. So <code>busy</code> shows how many threads worked in each round.</li>
</ul>
<figure class="intro-picture">${warpPicture([['1 round'], ['5 rounds'], ['2 rounds'], ['none']], 'One SM with many cores. On it runs one warp with four threads. Thread 0 has 1 round, thread 1 has 5, thread 2 has 2 and thread 3 has none.')}
<figcaption>Each circle is a thread, with the rounds that its loop has.</figcaption></figure>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def work(rounds, busy):
    i = cuda.grid(1)
    for n in range(rounds[i]):
        cuda.atomic.add(busy, n, 1)

jobs = np.array([1, 5, 2, 0])
rounds = cuda.to_device(jobs)
zeros = np.zeros(5, np.int32)
busy = cuda.to_device(zeros)
work[1, 4](rounds, busy)
print(busy.copy_to_host())
`, look: [[7, 8], [10, 10]],
  question: 'How many threads work in each round? What will Output show?',
  choices: {A: '[4 4 4 4 4]', B: '[1 5 2 0 0]', C: '[3 2 1 1 1]'}, right: 'C',
  why: {
    A: '<strong>Not quite: it is C.</strong> The loop goes on until all threads are finished, but a thread without a round left does no work. After round 1 only thread 1 is busy.',
    B: '<strong>Not quite: it is C.</strong> These are the rounds of each thread. The array <code>busy</code> shows the threads in each round. Three threads work in round 0, and only thread 1 is still busy in the last round.',
    C: '<strong>Yes, C.</strong> Three threads have a first round, and two have a second one. In the last three rounds only thread 1 works, and the other three threads wait.',
    '': '<strong>The answer is C.</strong> Three threads have a first round, and two have a second one. In the last three rounds only thread 1 works, and the other three threads wait.',
  },
  mapIntro: 'Watch how many threads still work in each round.',
  map,
  places: [
    {from: 6, to: 7, hold: JOBS, reads: JOBS.map((_, i) => [i, 'rounds', i]), say: 'Each thread reads how many rounds it has. In this picture the threads keep showing that number.'},
    {from: 8, to: 8, more: true, hold: JOBS, waits: [3], stores: [0, 1, 2].map(i => [i, 'busy', 0]), arrays: {busy: [3, 0, 0, 0, 0]}, say: 'Round 0: threads 0, 1 and 2 add 1. Thread 3 has no round at all, so it waits from the start.'},
    {from: 8, to: 8, more: true, hold: JOBS, waits: [0, 3], stores: [1, 2].map(i => [i, 'busy', 1]), arrays: {busy: [3, 2, 0, 0, 0]}, say: 'Round 1: thread 0 has finished its only round. Threads 1 and 2 go on.'},
    {from: 8, to: 8, hold: JOBS, waits: [0, 2, 3], stores: [2, 3, 4].map(n => [1, 'busy', n]), arrays: {busy: [3, 2, 1, 1, 1]}, say: 'Rounds 2, 3 and 4: only thread 1 still works. The other three threads wait until it has finished.'},
    {from: 15, to: 15, arrays: {busy: [3, 2, 1, 1, 1]}, say: 'The array <code>busy</code> is copied back to the CPU’s memory. It shows that fewer and fewer threads were busy.'},
  ],
  after: `<h3>How much work was possible?</h3>
<p>The four threads are one warp. The warp needs five rounds, because thread 1 has five. In that time four threads could do 4 × 5 = 20 rounds. These threads did 8, so there was room for 12 more.</p>
<p>A GPU does the most work when the threads of a warp have about the same number of rounds. Another warp does not wait for this one.</p>
<p class="takeaway"><strong>Remember:</strong> a loop in a warp takes as long as the thread with the most rounds.</p>`,
  tryIt: 'Change the list on line 10 to <code>[2, 2, 2, 2]</code>. That is the same amount of work: 8 rounds. How many rounds does the warp need now?',
  fix: {
    goal: 'Each place of <code>out</code> should hold the sum of the values up to that place, and that place counts too. For example, place 2 should hold 3 + 1 + 4 = 8. Now each thread leaves out its own value. Change one line.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def sum_up(a, out):
    i = cuda.grid(1)
    total = 0
    for n in range(i):
        total += a[n]
    out[i] = total

values = np.array([3, 1, 4, 1, 5])
a = cuda.to_device(values)
zeros = np.zeros(5, np.int32)
out = cuda.to_device(zeros)
sum_up[1, 5](a, out)
print(out.copy_to_host())
`, wanted: '[ 3  4  8  9 14]',
    hints: ['In the program that you were given, thread 0 does no round. How many rounds should it do?', 'Thread 2 needs the places 0, 1 and 2. That is three rounds, one more than its own number.'],
    solution: [['range(i)', 'range(i + 1)']],
    again: {find: /\[3, 1, 4, 1, 5\]/, put: '[2, 1, 2, 1, 2]', wanted: '[2 3 5 6 8]', words: 'Output shows the wanted text, but the kernel did not add up the values. The page put other values in the list, and Output was wrong.'},
    pass: 'Every sum is right now. Thread 4 has the most rounds, so the other threads wait for it.',
  },
  done: 'You can say how long a warp is busy with a loop, and which threads wait.',
};
