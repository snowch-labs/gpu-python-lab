// SPDX-License-Identifier: MIT
const program = (last, store = 'out[0] = 42') => `from numba import cuda
import numpy as np

@cuda.jit
def store(out):
    ${store}

values = np.zeros(4, np.int32)
out = cuda.to_device(values)
store[1, 1](out)
${last}
`;
const stored = [42, 0, 0, 0], all = ['values', 'python', 'out', 'gpu-code'];
export default {
  id: 'first-value', title: 'Write your first GPU value',
  objective: 'Run a kernel on the GPU and copy its result back.',
  topics: ['kernel', 'thread'],
  intro: `<p>A GPU is a second processor beside the CPU, the processor that runs your Python program. The GPU runs the functions that your program sends to it.</p>
<figure class="intro-picture"><svg class="gpu-map" viewBox="0 0 320 130" role="img" aria-label="The CPU, with a memory of its own, runs your Python program. The GPU, with a memory of its own, runs your function. The array of four zeros is in the GPU’s memory."><rect class="chip" x="1" y="1" width="150" height="128" rx="10"/><text class="h" x="12" y="22">CPU</text><text class="s" x="12" y="42">runs your program</text><rect class="memory" x="9" y="54" width="134" height="67" rx="7"/><text class="s" x="18" y="73">CPU memory</text><rect class="chip" x="167" y="1" width="150" height="128" rx="10"/><text class="h" x="178" y="22">GPU</text><text class="s" x="178" y="42">runs your function</text><rect class="memory" x="175" y="54" width="134" height="67" rx="7"/><text class="s" x="184" y="73">GPU memory</text><g class="cell"><rect x="187" y="83" width="28" height="28"/><text x="201" y="102" text-anchor="middle">0</text></g><g class="cell"><rect x="215" y="83" width="28" height="28"/><text x="229" y="102" text-anchor="middle">0</text></g><g class="cell"><rect x="243" y="83" width="28" height="28"/><text x="257" y="102" text-anchor="middle">0</text></g><g class="cell"><rect x="271" y="83" width="28" height="28"/><text x="285" y="102" text-anchor="middle">0</text></g></svg>
<figcaption>Each processor has its own memory.</figcaption></figure>
<p>This program makes an array with four zeros, <code>[0 0 0 0]</code>, in the GPU’s memory. An array is a row of values. Then the GPU runs the function <code>store</code>. <strong>For now, you only need line 6.</strong> Step 3 shows what the other lines do.</p>`,
  program: program('print(out.copy_to_host())'), look: [[6, 6]],
  question: 'Line 6 runs once, on the GPU. What will Output show?',
  choices: {A: '[42  0  0  0]', B: '[42 42 42 42]', C: '[0 0 0 0]'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> Line 6 stores 42 in <code>out[0]</code>, the first place. The other three places keep their 0.',
    B: '<strong>Not quite: it is A.</strong> Line 6 names one place, <code>out[0]</code>, and it ran once. The other three places keep their 0.',
    C: '<strong>Not quite: it is A.</strong> The GPU stored 42 in <code>out[0]</code>, the first place, and line 11 copied the array back before printing.',
    '': '<strong>The answer is A.</strong> Line 6 stores 42 in <code>out[0]</code>, the first place. The other three places keep their 0.',
  },
  mapIntro: 'The CPU and the GPU each have their own memory. Go through the program line by line and watch both.',
  map: {kernel: 'store', threads: 1},
  places: [
    {from: 1, to: 2, show: [], mark: [], say: 'These lines load two libraries. Numba translates Python functions for the GPU. NumPy makes arrays.'},
    {from: 4, to: 6, show: ['python'], mark: ['python'], say: 'Python reads the function <code>store</code>. The function does not run yet. <code>@cuda.jit</code> says that <code>store</code> is for the GPU. A function that runs on the GPU is called a <strong>kernel</strong>.'},
    {from: 8, to: 8, show: ['python', 'values'], mark: ['values'], say: 'The CPU makes an array of four zeros in its own memory. <code>np.int32</code> says that each value is a whole number stored in 32 bits.'},
    {from: 9, to: 9, show: ['python', 'values', 'out', 'to-gpu'], mark: ['out'], say: 'The four zeros are copied to the GPU’s memory. The program calls this second array <code>out</code>.'},
    {from: 10, to: 10, more: true, show: [...all, 'send'], mark: ['gpu-code'], say: '<strong>First, the code goes to the GPU.</strong> The GPU cannot run Python. So the CPU translates <code>store</code> into code for the GPU, and sends that code to the GPU’s memory.'},
    {from: 10, to: 10, more: true, show: all, mark: ['gpu-code', 'busy'], say: '<strong>Then the GPU gets its work.</strong> One run of a kernel is called a <strong>thread</strong>. Threads start in groups, and such a group is a block. The numbers <code>[1, 1]</code> ask for one block with one thread in it.'},
    {from: 10, to: 10, show: [...all, 'store'], mark: ['busy', 'out-values'], out: stored, say: '<strong>Now the thread runs line 6.</strong> The GPU gives the block to one SM (streaming multiprocessor), a group of cores. One core does the work of the thread. The thread stores 42 in <code>out[0]</code>.'},
    {from: 11, to: 11, show: [...all, 'copy', 'to-cpu'], mark: ['copy', 'copy-values'], out: stored, say: 'The array is copied back to the CPU’s memory, and <code>print</code> shows this copy. <code>values</code> still holds four zeros.'},
  ],
  after: `<h3>Why copy the result back?</h3>
<p>The CPU and the GPU each have a memory of their own. The kernel stored 42 in the GPU’s memory, but <code>print</code> runs on the CPU. So the array has to come back to the CPU’s memory first.</p>
<p class="small">The picture is simplified. A real GPU has more SMs, and each SM has more parts. Later lessons add them.</p>
<p class="takeaway"><strong>Remember:</strong> the GPU works on its own copy. Copy the result back before you print it.</p>`,
  tryIt: 'Change <code>[1, 1]</code> on line 10 to <code>[1, 4]</code>, so that four threads run the kernel. Run the program again. Output does not change, because all four threads store 42 in the same place. In the next lesson each thread gets a place of its own.',
  fix: {
    goal: 'The kernel in this program stores 7 in the third place, but Output shows <code>[0 0 0 0]</code>. Change one line, so that the program shows the GPU’s result.',
    program: program('print(values)', 'out[2] = 7'), wanted: '[0 0 7 0]',
    hints: ['Look at line 11. Which array did the kernel change: <code>values</code> or <code>out</code>?', 'The kernel changed <code>out</code>, in the GPU’s memory. Line 11 has to print a copy of <code>out</code>. Which call copies a GPU array back? Open Manuals and look under “Move data between CPU and GPU”.'],
    solution: [['print(values)', 'print(out.copy_to_host())']],
    // The same program with another number: the output has to come from the kernel.
    again: {find: /out\[2\] = 7\b/, put: 'out[2] = 5', wanted: '[0 0 5 0]', words: 'Output shows the wanted text, but not the number that the kernel stored. Print the array that comes back from the GPU.'},
    pass: 'The program now copies <code>out</code> back from the GPU’s memory and prints the copy. <code>values</code> in the CPU’s memory never changed.',
  },
  done: 'You ran a kernel on a GPU and copied its result back.',
};
