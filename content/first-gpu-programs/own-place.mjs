// SPDX-License-Identifier: MIT
import {blockPicture} from '../threads.mjs';
const stored = [0, 10, 20, 30], all = ['values', 'python', 'out', 'gpu-code'];
export default {
  id: 'own-place', title: 'Give each thread its own place',
  objective: 'Start four threads and let each one store its own value.',
  topics: ['block'],
  intro: `<p>A function that runs on the GPU is called a <strong>kernel</strong>. One run of a kernel is called a <strong>thread</strong>. Here four threads run the same kernel, and each thread stores a value of its own.</p>
<ul>
<li>Line 11: <code>[1, 4]</code> starts four threads as one group. Such a group is called a <strong>block</strong>.</li>
<li>Line 6: <code>cuda.grid(1)</code> gives each thread its own number. The thread calls its number <code>i</code>.</li>
</ul>
<figure class="intro-picture">${blockPicture({name: 'out', places: 4, numbers: ['', '', '', '']}, 'The GPU’s memory holds the array out with four places, and each holds 0. Below it is one block with four threads. The number i of each thread is not shown yet.')}
<figcaption>Each circle is a thread. Which number does each one get?</figcaption></figure>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def store(out):
    i = cuda.grid(1)
    out[i] = 10 * i

values = np.zeros(4, np.int32)
out = cuda.to_device(values)
store[1, 4](out)
print(out.copy_to_host())
`, look: [[6, 7], [11, 11]],
  question: 'Each of the four threads runs lines 6 and 7. What will Output show?',
  choices: {A: '[10 20 30 40]', B: '[ 0 10 20 30]', C: '[30  0  0  0]'}, right: 'B',
  why: {
    A: '<strong>Not quite: it is B.</strong> The threads are numbered from 0, not from 1. The first thread stores 10 * 0, which is 0, in <code>out[0]</code>.',
    B: '<strong>Yes, B.</strong> The threads have the numbers 0, 1, 2 and 3. Each thread stores 10 times its number in the place with that number.',
    C: '<strong>Not quite: it is B.</strong> The four threads do not store in the same place. Line 7 stores in <code>out[i]</code>, and <code>i</code> is different in each thread.',
    '': '<strong>The answer is B.</strong> The threads have the numbers 0, 1, 2 and 3. Each thread stores 10 times its number in the place with that number.',
  },
  mapIntro: 'Line 11 starts the threads. After that, watch what the four threads do in lines 6 and 7.',
  map: {kernel: 'store', threads: 4},
  places: [
    {from: 9, to: 10, show: ['python', 'values', 'out', 'to-gpu'], mark: ['out'], say: 'The CPU makes four zeros and copies them to the GPU’s memory. The GPU’s array is called <code>out</code>.'},
    {from: 11, to: 11, show: [...all, 'threads'], mark: ['gpu-code', 'busy'], say: 'The code of <code>store</code> goes to the GPU. Then <code>[1, 4]</code> starts one block with four threads. The block goes to one SM (streaming multiprocessor), a group of cores. Four cores there run the threads.'},
    {from: 6, to: 6, show: [...all, 'threads'], mark: ['busy', 'threads'], numbers: true, say: 'All four threads run this line. Each thread gets its own number: 0, 1, 2 or 3. So <code>i</code> is a different number in each thread.'},
    {from: 7, to: 7, show: [...all, 'threads', 'store'], mark: ['busy', 'threads', 'out-values'], numbers: true, out: stored, say: 'All four threads run this line. Each thread stores <code>10 * i</code> in <code>out[i]</code>. Thread 3 stores 30 in <code>out[3]</code>. Each thread uses a different place.'},
    {from: 12, to: 12, show: [...all, 'copy', 'to-cpu'], mark: ['copy', 'copy-values'], out: stored, say: 'When all four threads have ended, the array is copied back to the CPU’s memory, and <code>print</code> shows this copy.'},
  ],
  after: `<h3>One kernel, many threads</h3>
<p>You write the kernel for one thread. The GPU runs it in every thread, and the number <code>i</code> tells each thread which place to work on. This is how a GPU works through a long array: one thread for each place.</p>
<p>There is no loop in the program. The four threads run at the same time, so do not count on one thread ending before another.</p>
<p>The 1 in <code>cuda.grid(1)</code> means that the threads are numbered in one row. The GPU can also number threads in rows and columns.</p>
<p class="takeaway"><strong>Remember:</strong> <code>cuda.grid(1)</code> gives each thread its own number. The thread uses this number to find its own place.</p>`,
  tryIt: 'Change <code>10 * i</code> on line 7 to <code>i * i</code>. Decide first what Output will show, then run the program.',
  fix: {
    goal: 'The kernel in this program doubles the number in one place. All four numbers should be doubled, but only the first two are. Change one line.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def double(out):
    i = cuda.grid(1)
    out[i] = 2 * out[i]

values = np.array([5, 6, 7, 8])
out = cuda.to_device(values)
double[1, 2](out)
print(out.copy_to_host())
`, wanted: '[10 12 14 16]',
    hints: ['The numbers 5 and 6 are doubled, and 7 and 8 are not. How many threads ran?', 'Each thread doubles one number, and there are four numbers. Which line says how many threads start?'],
    solution: [['double[1, 2](out)', 'double[1, 4](out)']],
    again: {find: /\[5, 6, 7, 8\]/, put: '[1, 2, 3, 4]', wanted: '[2 4 6 8]', words: 'Output shows the wanted text, but the kernel did not double all four numbers. The page put other numbers on line 9, and Output was wrong.'},
    // More threads than places: the extra threads use memory after the end of the array.
    refuse(source) {
      const launch = /^double\[\s*(\d+)\s*,\s*(\d+)\s*\]/m.exec(source);
      return launch && launch[1] * launch[2] > 4 ? `This starts ${launch[1] * launch[2]} threads, but the array has only four places. Thread 4 and the threads after it would use a place after the end of the array.` : '';
    },
    pass: 'Four threads run now, one for each number. The kernel did not have to change.',
  },
  done: 'You ran one kernel in four threads, and each thread worked on its own place.',
};
