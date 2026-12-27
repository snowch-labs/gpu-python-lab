// SPDX-License-Identifier: MIT
import {threadsPicture} from '../threads.mjs';
import {barrierFault, paramName} from '../barriers.mjs';
const map = {arrays: [{name: 'a', values: [5, 1, 4, 2]}, {name: 'total', values: [0]}, {name: 'out', values: [0]}], threads: 5, names: [0, 1, 2, 3, 63], group: 'one block'};
export default {
  id: 'skipped-barrier', title: 'A barrier inside an if',
  objective: 'Find the right place for a barrier in a program with an if.',
  topics: ['deadlock'],
  // The picture shows who has a number to add. Who waits is the question.
  intro: `<p>A barrier is a line where the threads of a block wait for each other: <code>cuda.syncthreads()</code>. In this program it stands inside an <code>if</code>, so not every thread comes to it. The block runs on one SM, short for streaming multiprocessor, which is a group of cores.</p>
<ul>
<li>Line 7: only threads 0 to 3 have a number to add. The other 60 threads skip lines 8 to 10.</li>
<li>Lines 8 and 9: <code>cuda.atomic.add</code> adds the number to the total, and no other thread can change the total in between.</li>
<li>Lines 11 and 12: thread 63, the last one, stores the total as the result.</li>
</ul>
<figure class="intro-picture">${threadsPicture(map, {}, 'The GPU’s memory holds the array a with 5, 1, 4 and 2, and the arrays total and out with one place each. Below it stand threads 0, 1, 2, 3 and 63 of one block.')}
<figcaption>The block has 64 threads, and the picture shows five of them. The array <code>a</code> has numbers for threads 0 to 3.</figcaption></figure>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def add(a, total, out):
    i = cuda.grid(1)
    if i < a.size:
        cuda.atomic.add(
            total, 0, a[i])
        cuda.syncthreads()
    if i == 63:
        out[0] = total[0]

a = np.array([5, 1, 4, 2])
a = cuda.to_device(a)
zero = np.zeros(1, np.int64)
total = cuda.to_device(zero)
out = cuda.to_device(zero)
add[1, 64](a, total, out)
print(out.copy_to_host())
`, look: [[7, 12], [19, 19]],
  question: 'The four numbers add up to 12. What will Output show here?',
  choices: {A: '[12]', B: '[2]', C: '[0]'}, right: 'C',
  why: {
    A: '<strong>Not quite: it is C.</strong> A thread waits only at a barrier that it comes to. Thread 63 skips the barrier, so it reads the total before the others have added.',
    B: '<strong>Not quite: it is C.</strong> The 2 is the number that thread 3 adds. Thread 63 has no number, and it does not wait for the others. It reads the total before they have added.',
    C: '<strong>Yes, C.</strong> A thread waits only at a barrier that it comes to. Thread 63 skips the barrier, so it reads the total before the others have added.',
    '': '<strong>The answer is C.</strong> A thread waits only at a barrier that it comes to. Thread 63 skips the barrier, so it reads the total before the others have added.',
  },
  mapIntro: 'Watch thread 63. The picture leaves out threads 4 to 62. SM is short for streaming multiprocessor, the group of cores that runs the block.',
  map,
  places: [
    {from: 7, to: 7, say: 'The test is true for threads 0 to 3. It is false for thread 63, so this thread skips the next three lines.'},
    {from: 11, to: 12, hold: ['', '', '', '', 0], reads: [[4, 'total', 0]], more: true, say: 'Thread 63 has skipped the barrier. It reads the total now, while the other threads are still at work, and it finds 0.'},
    {from: 12, to: 12, hold: ['', '', '', '', 0], stores: [[4, 'out', 0]], arrays: {out: [0]}, say: 'Thread 63 stores the 0 as the result.'},
    {from: 8, to: 9, hold: [5, 1, 4, 2, ''], stores: [0, 1, 2, 3].map(i => [i, 'total', 0]), arrays: {total: [12]}, say: 'Threads 0 to 3 add their numbers, one after the other. The total is 12, but the result is stored already.'},
    {from: 10, to: 10, waits: [0, 1, 2, 3], arrays: {total: [12]}, say: 'These four threads come to the barrier. The simulated GPU lets them go on when all other threads have ended. A real GPU can wait here for ever.'},
    {from: 20, to: 20, arrays: {total: [12]}, say: 'The array <code>out</code> is copied back to the CPU’s memory, and the program prints 0.'},
  ],
  after: `<h3>What does a real GPU do?</h3>
<p>The rule is that all threads of a block come to the barrier, or none of them. When a program breaks this rule, nobody can say what happens. It can wait for ever, which is called a <strong>deadlock</strong>, or give wrong numbers.</p>
<p>So a barrier stands outside every <code>if</code> that is true for some threads only. In this program it belongs below line 10, as far to the left as the word <code>if</code>.</p>
<p class="takeaway"><strong>Remember:</strong> a barrier works only when every thread of the block comes to it.</p>`,
  tryIt: 'Move line 10 to the left, so that it starts below the word <code>if</code> of line 7. What does Output show now?',
  fix: {
    goal: 'This program counts the hot days, which have more than 25 degrees. There are three of them, so Output should show [3]. Instead it shows [0]. Thread 40 stores the result. Change where one line stands.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def count(a, hot, out):
    i = cuda.grid(1)
    if i < a.size:
        if a[i] > 25:
            cuda.atomic.add(
                hot, 0, 1)
            cuda.syncthreads()
    if i == 40:
        out[0] = hot[0]

days = [28, 19, 31, 24, 25, 30]
a = cuda.to_device(np.array(days))
zero = np.zeros(1, np.int64)
hot = cuda.to_device(zero)
out = cuda.to_device(zero)
count[1, 64](a, hot, out)
print(out.copy_to_host())
`, wanted: '[3]',
    hints: ['Only the threads with a hot day come to the barrier. Does thread 40 come to it?', 'The barrier stands inside two <code>if</code> lines. Every thread should run it, whether it has a day or not. How far to the left does it have to start?'],
    solution: [['            cuda.syncthreads()', '    cuda.syncthreads()']],
    again: {find: /\[28, 19, 31, 24, 25, 30\]/, put: '[26, 27, 3, 40, 33, 31]', wanted: '[5]', words: 'Output shows the wanted count, but the program is wrong for other days. Let the threads count the hot days in <code>a</code>.'},
    refuse(source) {
      return {
        inside: 'The barrier still stands inside an <code>if</code>, so some threads skip it.',
        'before-read': 'No barrier stands between the line that adds and the line that reads the count. So thread 40 can still read too early.',
      }[barrierFault(source, paramName(source, 1))] ?? '';
    },
    pass: 'Every thread of the block comes to the barrier now, also the 58 threads without a day.',
  },
  done: 'You know where a barrier may stand, and what happens when some threads skip it.',
};
