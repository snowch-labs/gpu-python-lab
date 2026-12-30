// SPDX-License-Identifier: MIT
import {blockPicture} from '../threads.mjs';
const stored = [0, 10, 20, 30], all = ['values', 'python', 'out', 'gpu-code'];
export default {
  id: 'end-of-array', title: 'Stop at the end of the array',
  objective: 'Start more threads than the array has places, safely.',
  topics: ['launch'],
  intro: `<p>The function <code>store</code> runs on the GPU, so it is called a kernel. One run of a kernel is a thread. This program starts six threads, but its array has only four places.</p>
<ul>
<li>Line 12 starts six threads as one group, which is called a block. Their numbers are 0 to 5.</li>
<li>Line 7 lets a thread go on to line 8 only if its number is less than <code>out.size</code>, the number of places in the array.</li>
</ul>
<figure class="intro-picture">${blockPicture({name: 'out', places: 4, numbers: [0, 1, 2, 3, 4, 5]}, 'The GPU’s memory holds the array out with four places, and each holds 0. Below it is one block with six threads, 0 to 5.')}
<figcaption>Each circle is a thread, with its number.</figcaption></figure>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def store(out):
    i = cuda.grid(1)
    if i < out.size:
        out[i] = 10 * i

values = np.zeros(4, np.int32)
out = cuda.to_device(values)
store[1, 6](out)
print(out.copy_to_host())
`, look: [[7, 8], [12, 12]],
  question: 'Six threads run the kernel. What will Output show?',
  choices: {A: '[ 0 10 20 30]', B: '[ 0 10 20 30 40 50]', C: '[20 30 40 50]'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> Threads 0 to 3 each store a value. For threads 4 and 5 the answer to line 7 is no, so these two threads store nothing.',
    B: '<strong>Not quite: it is A.</strong> The array has four places, and more threads do not make it longer. Line 7 keeps threads 4 and 5 away from line 8.',
    C: '<strong>Not quite: it is A.</strong> Each thread uses the place with its own number. Threads 0 to 3 have a place, and threads 4 and 5 do not.',
    '': '<strong>The answer is A.</strong> Threads 0 to 3 each store a value. For threads 4 and 5 the answer to line 7 is no, so these two threads store nothing.',
  },
  mapIntro: 'Watch what threads 4 and 5 do at line 7.',
  map: {kernel: 'store', threads: 6},
  places: [
    {from: 12, to: 12, show: [...all, 'threads'], mark: ['gpu-code', 'busy'], say: 'The array and the code are in the GPU’s memory. Now one block with six threads starts. One SM, a group of cores, runs all six.'},
    {from: 6, to: 6, show: [...all, 'threads'], mark: ['busy', 'threads'], numbers: true, say: 'Each thread gets its number, 0 to 5. The array has places 0 to 3 only. There is no place 4 and no place 5.'},
    {from: 7, to: 7, show: [...all, 'threads'], mark: ['busy', 'threads'], numbers: true, active: 4, say: 'Every thread asks: is my number less than <code>out.size</code>, which is 4? For threads 0 to 3 the answer is yes. For threads 4 and 5 it is no.'},
    {from: 8, to: 8, show: [...all, 'threads', 'store'], mark: ['busy', 'threads', 'out-values'], numbers: true, active: 4, out: stored, say: 'Only threads 0 to 3 run this line. Threads 4 and 5 wait, and they store nothing.'},
    {from: 13, to: 13, show: [...all, 'copy', 'to-cpu'], mark: ['copy', 'copy-values'], out: stored, say: 'All six threads have ended. The array is copied back, and it still has four places.'},
  ],
  after: `<h3>Why start more threads than places?</h3>
<p>Starting a kernel is called a <strong>launch</strong>. Threads start in blocks, and all blocks of one launch have the same size. The length of an array seldom fits exactly. So a program starts a few threads too many, and a test such as line 7 stops the extra threads.</p>
<h3>What if the test is missing?</h3>
<p>Then thread 4 stores just after the end of the array. The simulated GPU of this course notices a store so close to the end, and stops the program. It does not notice every store outside an array: one far from the end can go unseen. A real GPU usually says nothing, and the store can damage other data.</p>
<p class="takeaway"><strong>Remember:</strong> before a thread uses its number as a place, test that the array has such a place.</p>`,
  tryIt: 'Change line 7 to <code>if i &lt; 6:</code> so that all six threads go on to line 8. Run the program, and read in Output which place does not exist. Output calls the number of a place its index.',
  fix: {
    goal: 'This program should double every number in the array, but the last two numbers stay as they are. Change one line, so that the program is right for an array of any length up to eight.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def double(out):
    i = cuda.grid(1)
    if i < 3:
        out[i] = 2 * out[i]

values = np.array([5, 6, 7, 8, 9])
out = cuda.to_device(values)
double[1, 8](out)
print(out.copy_to_host())
`, wanted: '[10 12 14 16 18]',
    hints: ['Eight threads start, so there are enough threads. Which threads does line 7 stop?', 'Line 7 stops every thread from number 3 on. The array itself knows how many places it has: <code>out.size</code>.'],
    solution: [['    if i < 3:', '    if i < out.size:']],
    // A shorter array: the test has to ask the array for its length.
    again: {find: /\[5, 6, 7, 8, 9\]/, put: '[1, 2, 3, 4]', wanted: '[2 4 6 8]', words: 'All five numbers are doubled now, but the page also tried an array with four places, and the program was wrong. Let line 7 ask the array for its length.'},
    pass: 'Line 7 asks the array for its length, so the kernel works for a longer or a shorter array too. The page also tried an array with four places.',
  },
  done: 'Your kernel can run in more threads than the array has places.',
};
