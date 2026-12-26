// SPDX-License-Identifier: MIT
import {warpPicture} from '../threads.mjs';
const map = {arrays: [{name: 'done', values: [0]}, {name: 'seen', values: [0, 0, 0, 0]}], threads: 4, group: 'one warp'}, all = [0, 1, 2, 3];
export default {
  id: 'wait-at-an-if', title: 'When threads take different ways',
  objective: 'Find out what a thread does while others run the lines of an if.',
  // The picture shows who runs which side. It says nothing about waiting, because that is the question.
  intro: `<p>The four threads of this program are one warp. They run each line together: picture a wait after every line, until all threads of the warp have finished it. Now the warp meets an <code>if</code> with an <code>else</code>.</p>
<ul>
<li>Line 7: threads 0 and 1 take the <code>if</code> side, and threads 2 and 3 the <code>else</code> side.</li>
<li>Lines 8 and 10 add to <code>done[0]</code>, one thread after the other.</li>
<li>Line 11 stores what the thread finds in <code>done[0]</code> at that moment.</li>
</ul>
<figure class="intro-picture">${warpPicture([['adds 1', 'on line 8'], ['adds 1', 'on line 8'], ['adds 5', 'on line 10'], ['adds 5', 'on line 10']], 'One SM with many cores. On it runs one warp with four threads. Threads 0 and 1 add 1 on line 8. Threads 2 and 3 add 5 on line 10. All four run line 11.')}
<figcaption>Each circle is a thread. Each small bar is a core. All four threads run line 11.</figcaption></figure>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def ways(done, seen):
    i = cuda.grid(1)
    if i < 2:
        cuda.atomic.add(done, 0, 1)
    else:
        cuda.atomic.add(done, 0, 5)
    seen[i] = done[0]

one = np.zeros(1, np.int32)
four = np.zeros(4, np.int32)
done = cuda.to_device(one)
seen = cuda.to_device(four)
ways[1, 4](done, seen)
print(seen.copy_to_host())
`, look: [[7, 11]],
  question: 'Each thread runs only one of lines 8 and 10. What will Output show?',
  choices: {A: '[12 12 12 12]', B: '[ 2  2 12 12]', C: '[ 1  2  7 12]'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> A thread that skips a line waits there for the others. So no thread comes to line 11 before all four have added. Then each of them finds 12.',
    B: '<strong>Not quite: it is A.</strong> Threads 0 and 1 do not run ahead to line 11. They skip line 10, so they wait there while threads 2 and 3 add 5.',
    C: '<strong>Not quite: it is A.</strong> No thread goes on to line 11 alone. The warp runs line 11 when both sides are done, so every thread finds 12.',
    '': '<strong>The answer is A.</strong> A thread that skips a line waits there for the others. So no thread comes to line 11 before all four have added. Then each of them finds 12.',
  },
  mapIntro: 'Watch the threads that skip a line. The table below the picture fills in, one row for each line.',
  map,
  places: [
    {from: 6, to: 6, hold: all, row: ['i', ...all], say: 'The four threads of the warp get their numbers together.'},
    {from: 7, to: 7, hold: all, row: ['<code>i &lt; 2</code>', 'yes', 'yes', 'no', 'no'], say: 'The test is true for threads 0 and 1, and false for threads 2 and 3. So the threads of this warp take different ways. This is called <strong>divergence</strong>.'},
    {from: 10, to: 10, hold: all, waits: [0, 1], stores: [[2, 'done', 0], [3, 'done', 0]], arrays: {done: [10]}, row: ['adds', 'waits', 'waits', 5, 5], say: 'The warp runs one side after the other, and the simulated GPU starts with the <code>else</code> side. Threads 2 and 3 add 5 each. Threads 0 and 1 skip this line, so they wait.'},
    {from: 8, to: 8, hold: all, waits: [2, 3], stores: [[0, 'done', 0], [1, 'done', 0]], arrays: {done: [12]}, row: ['adds', 1, 1, 'waits', 'waits'], say: 'Now threads 0 and 1 add 1 each. Threads 2 and 3 skip this line, so now they wait.'},
    {from: 11, to: 11, hold: [12, 12, 12, 12], stores: all.map(i => [i, 'seen', i]), arrays: {done: [12], seen: [12, 12, 12, 12]}, row: ['finds', 12, 12, 12, 12], say: 'Both sides are done, and the warp is together again. Each thread reads <code>done[0]</code>, finds 12, and stores it.'},
    {from: 18, to: 18, arrays: {done: [12], seen: [12, 12, 12, 12]}, say: 'The array <code>seen</code> is copied back to the CPU’s memory. The four numbers show that no thread ran ahead.'},
  ],
  after: `<h3>Threads that skip a line wait</h3>
<p>The warp runs one side of the <code>if</code> after the other, so it needs the time of both sides. Which side comes first is up to the GPU. Here the result is the same either way.</p>
<p>When all threads of a warp take the same way, nobody waits, and the other side costs no time.</p>
<p>This is how to picture it. Some real GPUs let the threads of a warp go on by themselves. When a result depends on the wait, the program needs a real one, and chapter 3 shows it.</p>
<p class="takeaway"><strong>Remember:</strong> when the threads of a warp take different ways, the threads that skip a line wait for the others.</p>`,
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
