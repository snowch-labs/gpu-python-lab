// SPDX-License-Identifier: MIT
import {threadsPicture} from '../threads.mjs';

const map = {arrays: [{name: 'sums', values: [0, '…', 0]}, {name: 'out', values: [0]}], threads: 2, names: [0, 63], group: 'one block'};
export default {
  id: 'another-result', title: 'Use the result of another thread',
  objective: 'Make the threads of a block wait for each other.',
  intro: `<p>A thread can use a number that another thread of its block has worked out. In this program thread 0 needs the result of thread 63.</p>
<figure class="intro-picture">${threadsPicture(map, {}, 'Two arrays in the GPU’s memory, called sums and out. All places hold 0. Below them stand thread 0 and thread 63, the first and the last thread of one block.')}
<figcaption>The block has 64 threads. The picture shows the first and the last one.</figcaption></figure>
<ul>
<li>Lines 7 to 9: each thread adds up ones. Thread 0 adds one of them, and thread 63 adds 64 of them.</li>
<li>Line 10: each thread stores its sum in its own place of <code>sums</code>.</li>
<li>Lines 11 and 12: thread 0 reads the sum of thread 63.</li>
</ul>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def report(a, sums, out):
    i = cuda.grid(1)
    total = 0
    for k in range(i + 1):
        total += a[k]
    sums[i] = total
    if i == 0:
        out[0] = sums[63]

a = np.ones(64, np.int64)
a = cuda.to_device(a)
zeros = np.zeros(64, np.int64)
sums = cuda.to_device(zeros)
one = np.zeros(1, np.int64)
out = cuda.to_device(one)
report[1, 64](a, sums, out)
print(out.copy_to_host())
`, look: [[7, 12]],
  question: 'Thread 63 stores 64. What will Output show?',
  choices: {A: '[64]', B: '[0]', C: '[1]'}, right: 'B',
  why: {
    A: '<strong>Not quite: it is B.</strong> Thread 0 has only one number to add, so it is finished early. It reads place 63 before thread 63 has stored its 64 there.',
    B: '<strong>Yes, B.</strong> Thread 0 has only one number to add, so it is finished early. It reads place 63 before thread 63 has stored its 64 there.',
    C: '<strong>Not quite: it is B.</strong> The 1 is the sum of thread 0 itself, and it stands in place 0. Thread 0 reads place 63, and thread 63 has not stored its 64 there yet.',
    '': '<strong>The answer is B.</strong> Thread 0 has only one number to add, so it is finished early. It reads place 63 before thread 63 has stored its 64 there.',
  },
  mapIntro: 'Watch which thread comes to place 63 first.',
  map,
  places: [
    {from: 7, to: 9, hold: [1, '…'], say: 'Thread 0 adds one number and is finished. Thread 63 has 64 numbers to add, and it is still in its loop.'},
    {from: 10, to: 10, hold: [1, '…'], stores: [[0, 'sums', 0]], arrays: {sums: [1, '…', 0]}, say: 'Thread 0 stores its sum in place 0. Place 63 still holds the 0 from the start.'},
    {from: 11, to: 12, hold: [0, '…'], reads: [[0, 'sums', 2]], arrays: {sums: [1, '…', 0]}, more: true, say: 'Thread 0 does not wait. It reads place 63 now, and finds the 0.'},
    {from: 12, to: 12, hold: [0, '…'], stores: [[0, 'out', 0]], arrays: {sums: [1, '…', 0], out: [0]}, say: 'Thread 0 stores this 0 as the result. Thread 0 has no more lines to run.'},
    {from: 10, to: 10, hold: ['', 64], stores: [[1, 'sums', 2]], arrays: {sums: [1, '…', 64], out: [0]}, say: 'Now thread 63 has added all its numbers. It stores 64 in place 63, but this is too late for thread 0.'},
    {from: 21, to: 21, arrays: {sums: [1, '…', 64], out: [0]}, say: 'The array <code>out</code> is copied back to the CPU’s memory, and the program prints 0.'},
  ],
  after: `<h3>How can thread 0 wait?</h3>
<p>The call <code>cuda.syncthreads()</code> makes each thread of the block wait there, until all threads of the block have come to this line. Such a line is called a <strong>barrier</strong>. The name of the call is short for synchronize threads.</p>
<p>The barrier belongs between storing and reading. When thread 0 goes on, all 64 sums are in their places.</p>
<p>A missing barrier does not always show. When all threads have the same amount of work, the result is often right by luck.</p>
<p class="takeaway"><strong>Remember:</strong> a barrier belongs between the line that stores a number and the line where another thread reads it.</p>`,
  tryIt: 'Add the line <code>cuda.syncthreads()</code> between line 10 and line 11, as far to the right as the word <code>if</code>. What does Output show now?',
  fix: {
    goal: 'You save 5 coins each week for 64 weeks. Thread 0 works out what you have after the first week, thread 1 after the second week, and so on. Then each thread works out how much is still missing to the last sum. After the first week you have 5 of 320 coins, so 315 are missing. The program shows the first four results. They should be 315, 310, 305 and 300, but all of them are below 0. Move one line.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def missing(a, have, left):
    i = cuda.grid(1)
    total = 0
    cuda.syncthreads()
    for week in range(i + 1):
        total += a[week]
    have[i] = total
    left[i] = have[63] - total

a = np.ones(64, np.int64) * 5
a = cuda.to_device(a)
zeros = np.zeros(64, np.int64)
have = cuda.to_device(zeros)
left = cuda.to_device(zeros)
missing[1, 64](a, have, left)
print(left.copy_to_host()[:4])
`, wanted: '[315 310 305 300]',
    hints: ['The program has a barrier already. Which work do the threads do before the barrier, and which work after it?', 'Every thread reads <code>have[63]</code>. When all threads go on from the barrier, thread 63 must have stored its sum already.'],
    solution: [['    cuda.syncthreads()\n    for week in range(i + 1):\n        total += a[week]\n    have[i] = total\n', '    for week in range(i + 1):\n        total += a[week]\n    have[i] = total\n    cuda.syncthreads()\n']],
    again: {find: /\* 5/, put: '* 3', wanted: '[189 186 183 180]', words: 'Output shows the wanted numbers, but the kernel did not work them out. The page put 3 coins in place of 5, and Output was wrong.'},
    refuse(source) {
      const code = source.replace(/#.*/g, ''), store = code.search(/\bhave\[i\]\s*=/), read = code.search(/have\[63\]/);
      return store >= 0 && read >= 0 && !/^    cuda\.syncthreads\(\)/m.test(code.slice(store, read)) ? 'No barrier stands between the line that stores in <code>have</code> and the line that reads <code>have[63]</code>. So a thread can still read too early.' : '';
    },
    pass: 'All threads store their sum before any of them reads the last one.',
  },
  done: 'You can make the threads of a block wait until a result is there.',
};
