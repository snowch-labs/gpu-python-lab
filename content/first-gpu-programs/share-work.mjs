// SPDX-License-Identifier: MIT
const stored = [0, 10, 20, 30, 40, 50], all = ['values', 'python', 'out', 'gpu-code'];
export default {
  id: 'share-work', title: 'Share the work between the SMs',
  objective: 'Start two blocks, so that two parts of the GPU work.',
  intro: `<p>A GPU has groups of cores. Such a group is called an SM, short for streaming multiprocessor. With one block, one SM runs all the threads, and the other SMs have nothing to do. This program starts two blocks, so that two SMs can work at the same time.</p>
<ul>
<li>Line 12: <code>[2, 3]</code> starts two blocks. Each block has three threads.</li>
<li>Line 6 gives each thread its number.</li>
</ul>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def store(out):
    i = cuda.grid(1)
    if i < out.size:
        out[i] = 10 * i

values = np.zeros(6, np.int32)
out = cuda.to_device(values)
store[2, 3](out)
print(out.copy_to_host())
`, look: [[6, 6], [12, 12]],
  question: 'Two blocks run the same kernel. What will Output show?',
  choices: {A: '[ 0 10 20  0 10 20]', B: '[ 0 10 20  0  0  0]', C: '[ 0 10 20 30 40 50]'}, right: 'C',
  why: {
    A: '<strong>Not quite: it is C.</strong> The numbers do not start again at 0 in the second block. They go on, so the second block has threads 3, 4 and 5.',
    B: '<strong>Not quite: it is C.</strong> Both blocks run the kernel. The second block has threads 3, 4 and 5, and these threads store values too.',
    C: '<strong>Yes, C.</strong> The first block has threads 0, 1 and 2. The numbers go on in the second block, which has threads 3, 4 and 5.',
    '': '<strong>The answer is C.</strong> The first block has threads 0, 1 and 2. The numbers go on in the second block, which has threads 3, 4 and 5.',
  },
  mapIntro: 'Watch where the two blocks go, and which numbers their threads get.',
  map: {kernel: 'store', threads: 3, blocks: 2, places: 6},
  places: [
    {from: 12, to: 12, show: [...all, 'threads'], mark: ['gpu-code', 'busy'], say: 'The array and the code are in the GPU’s memory. This line starts two blocks. The GPU gives each block to an SM that has room. Here SM 1 gets block 0, and SM 2 gets block 1.'},
    {from: 6, to: 6, show: [...all, 'threads'], mark: ['busy', 'threads'], numbers: true, say: 'Each thread gets its number. Block 0 has the threads 0, 1 and 2. Block 1 goes on with 3, 4 and 5. No number comes twice.'},
    {from: 7, to: 8, show: [...all, 'threads', 'store'], mark: ['busy', 'threads', 'out-values'], numbers: true, out: stored, say: 'All six numbers are less than 6, so every thread stores its value. Both SMs store in the same array, because all SMs use the GPU’s memory.'},
    {from: 13, to: 13, show: [...all, 'copy', 'to-cpu'], mark: ['copy', 'copy-values'], out: stored, say: 'When both blocks have ended, the array is copied back to the CPU’s memory.'},
  ],
  after: `<h3>Why use blocks?</h3>
<p>All threads of one block run on the same SM. So a program with one block keeps only one SM busy. With many blocks, the GPU can share the work between all its SMs.</p>
<p>You do not say which SM runs which block. The GPU decides. An SM can hold several blocks at once. When all SMs are full, the other blocks wait. So the same program runs on a small GPU and on a large GPU.</p>
<p>Do not count on block 0 ending before block 1. Any block can be the first to end.</p>
<p class="takeaway"><strong>Remember:</strong> in <code>[2, 3]</code> the first number says how many blocks start, and the second number says how many threads each block has.</p>`,
  tryIt: 'Change <code>[2, 3]</code> to <code>[3, 2]</code>. Decide first whether Output will change, then run the program.',
  fix: {
    goal: 'This program should double all five numbers, but the last one stays as it is. Change one line. Leave two threads in each block.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def double(out):
    i = cuda.grid(1)
    if i < out.size:
        out[i] = 2 * out[i]

values = np.array([5, 6, 7, 8, 9])
out = cuda.to_device(values)
double[2, 2](out)
print(out.copy_to_host())
`, wanted: '[10 12 14 16 18]',
    hints: ['Two blocks with two threads make four threads, and there are five numbers.', 'Another block brings two more threads. Which number on line 12 says how many blocks start?'],
    solution: [['double[2, 2](out)', 'double[3, 2](out)']],
    again: {find: /\[5, 6, 7, 8, 9\]/, put: '[1, 2, 3, 4, 5]', wanted: '[ 2  4  6  8 10]', words: 'Output shows the wanted text, but the kernel did not double all five numbers. The page put other numbers on line 10, and Output was wrong.'},
    refuse(source) {
      const launch = /^double\[\s*(\d+)\s*,\s*(\d+)\s*\]/m.exec(source);
      return launch && launch[2] !== '2' ? `Now each block has ${launch[2]} ${launch[2] === '1' ? 'thread' : 'threads'}. Leave two threads in each block, and change how many blocks start.` : '';
    },
    pass: 'Three blocks start six threads. The test on line 7 stops the last thread, because the array has no place 5.',
  },
  done: 'Your kernel can use more than one SM.',
};
