// SPDX-License-Identifier: MIT
import {warpPicture} from '../threads.mjs';
const map = {arrays: [{name: 'done', values: [0]}, {name: 'seen', values: [0, 0, 0, 0]}], threads: 4, group: 'one warp'}, all = [0, 1, 2, 3];
export default {
  id: 'wait-at-an-if', title: 'When threads take different ways',
  objective: 'Find out what a thread does while others run the lines of an if.',
  // The picture shows who runs line 8 and who skips it. It says nothing about waiting, because that is the question.
  intro: `<p>An SM, short for streaming multiprocessor, is a part of the GPU with many cores. It takes threads in groups of up to 32. Such a group is called a <strong>warp</strong>. Its threads run the same line at the same time. Here four threads are one warp, but only threads 0 and 1 have a reason to run line 8.</p>
<ul>
<li>Line 8 adds 1 to <code>done[0]</code>, one thread after the other.</li>
<li>Line 9 stores what the thread finds in <code>done[0]</code> at that moment.</li>
</ul>
<figure class="intro-picture">${warpPicture([['runs', 'line 8'], ['runs', 'line 8'], ['skips', 'line 8'], ['skips', 'line 8']], 'One SM with many cores. On it runs one warp with four threads. Threads 0 and 1 run line 8. Threads 2 and 3 skip line 8. All four run line 9.')}
<figcaption>Each circle is a thread. Each small bar is a core. All four threads run line 9.</figcaption></figure>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def ways(done, seen):
    i = cuda.grid(1)
    if i < 2:
        cuda.atomic.add(done, 0, 1)
    seen[i] = done[0]

one = np.zeros(1, np.int32)
four = np.zeros(4, np.int32)
done = cuda.to_device(one)
seen = cuda.to_device(four)
ways[1, 4](done, seen)
print(seen.copy_to_host())
`, look: [[7, 9]],
  question: 'Threads 2 and 3 skip line 8. What will Output show?',
  choices: {A: '[2 2 2 2]', B: '[2 2 0 0]', C: '[1 2 0 0]'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> Threads 2 and 3 skip line 8, but they do not run ahead. They wait until threads 0 and 1 have added. Then all four run line 9 together.',
    B: '<strong>Not quite: it is A.</strong> Threads 2 and 3 skip line 8, but they do not run ahead to line 9. They wait until threads 0 and 1 have added.',
    C: '<strong>Not quite: it is A.</strong> Thread 0 does not go on alone after it has added. The threads of a warp run line 9 together, when line 8 is finished for all of them.',
    '': '<strong>The answer is A.</strong> Threads 2 and 3 skip line 8, but they do not run ahead. They wait until threads 0 and 1 have added. Then all four run line 9 together.',
  },
  mapIntro: 'Watch threads 2 and 3 while the others run line 8.',
  map,
  places: [
    {from: 6, to: 6, hold: all, say: 'The four threads of the warp get their numbers together.'},
    {from: 7, to: 7, hold: all, say: 'The test is true for threads 0 and 1, and false for threads 2 and 3. So the threads of this warp take different ways.'},
    {from: 8, to: 8, hold: all, waits: [2, 3], stores: [[0, 'done', 0], [1, 'done', 0]], arrays: {done: [2]}, say: 'Threads 0 and 1 add 1, one after the other. Threads 2 and 3 have nothing to do here. They wait, and do not run ahead to line 9.'},
    {from: 9, to: 9, hold: [2, 2, 2, 2], stores: all.map(i => [i, 'seen', i]), arrays: {done: [2], seen: [2, 2, 2, 2]}, say: 'All threads are together again. Each one reads <code>done[0]</code>, finds a 2, and stores it.'},
    {from: 16, to: 16, arrays: {done: [2], seen: [2, 2, 2, 2]}, say: 'The array <code>seen</code> is copied back to the CPU’s memory. The four numbers show that no thread ran ahead.'},
  ],
  after: `<h3>What about else?</h3>
<p>When an <code>if</code> has an <code>else</code>, the warp runs one side after the other. While some threads run the first side, the others wait. Then they change roles. So the warp needs the time of both sides.</p>
<p>This is called <strong>divergence</strong>: threads of one warp take different ways. When all threads of the warp take the same way, nobody waits, and the other side costs no time.</p>
<p>Other warps do not wait. They go on by themselves.</p>
<p>The simulated GPU always lets the threads meet before line 9. On some real GPUs, threads 2 and 3 may go on first, and Output can show other numbers. So never write a program whose result depends on this.</p>
<p class="takeaway"><strong>Remember:</strong> when the threads of a warp take different ways, some of them wait.</p>`,
  tryIt: 'Change <code>i &lt; 2</code> to <code>i &lt; 4</code>. All four threads take the same way now. What does each thread find in <code>done[0]</code>?',
  fix: {
    goal: 'A sensor sometimes sends a number below 0 by mistake, and this program stores 0 instead. Output is right already, but the threads take different ways, so some of them wait for the others. Replace lines 7 to 10 by one line without <code>if</code>. The function <code>max</code> gives the larger of two numbers: <code>max(-3, 0)</code> is 0.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def repair(a, out):
    i = cuda.grid(1)
    if a[i] < 0:
        out[i] = 0
    else:
        out[i] = a[i]

a = np.array([4, -1, 7, -3, 0, 9])
a = cuda.to_device(a)
zeros = np.zeros(6, np.int32)
out = cuda.to_device(zeros)
repair[1, 6](a, out)
print(out.copy_to_host())
`, wanted: '[4 0 7 0 0 9]',
    hints: ['The new line stores a value in <code>out[i]</code>. For 4 it is 4, and for -1 it is 0. Which two numbers do you give to <code>max</code>?', 'One of the two numbers is the same in every thread, and the other is the number that the sensor sent.'],
    solution: [['    if a[i] < 0:\n        out[i] = 0\n    else:\n        out[i] = a[i]', '    out[i] = max(a[i], 0)\n\n\n']],
    again: {find: /\[4, -1, 7, -3, 0, 9\]/, put: '[-5, 6, -2, 1, 8, -9]', wanted: '[0 6 0 1 8 0]', words: 'Output shows the wanted text, but the kernel did not repair the numbers. The page put other numbers in the array <code>a</code>, and Output was wrong.'},
    refuse(source) {
      return /^[^#\n]*\bif\b/m.test(source) ? 'The kernel still has an <code>if</code>, so its threads take different ways. Let every thread run the same line, with <code>max</code>.' : '';
    },
    pass: 'All six threads run the same line now, so none of them waits for the others.',
  },
  done: 'You know why threads of one warp should take the same way.',
};
