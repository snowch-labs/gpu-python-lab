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
  intro: `<p>A GPU is a second processor beside the CPU, the processor that runs your Python program. The GPU in this course has its own memory, and it runs the functions that your program sends to it.</p>
<p>This program makes an array with four zeros, <code>[0 0 0 0]</code>, in the GPU’s memory. An array is a row of values. Then the GPU runs the function <code>store</code>.</p>
<p><strong>For now, you only need the marked line, line 6.</strong> Step 3 shows what the other lines do.</p>`,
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
    {from: 4, to: 6, show: ['python'], mark: ['python'], say: 'Python reads the function <code>store</code>. The function does not run yet. <code>@cuda.jit</code> says that <code>store</code> is for the GPU.'},
    {from: 8, to: 8, show: ['python', 'values'], mark: ['values'], say: 'The CPU makes an array of four zeros in its own memory. <code>np.int32</code> says that each value is a whole number stored in 32 bits.'},
    {from: 9, to: 9, show: ['python', 'values', 'out', 'to-gpu'], mark: ['out'], say: 'The four zeros are copied to the GPU’s memory. The program calls this second array <code>out</code>.'},
    {from: 10, to: 10, more: true, show: [...all, 'send'], mark: ['gpu-code'], say: '<strong>First, the code goes to the GPU.</strong> The GPU cannot run Python. So the CPU translates <code>store</code> into code for the GPU, and sends that code to the GPU’s memory.'},
    {from: 10, to: 10, show: [...all, 'store'], mark: ['gpu-code', 'busy', 'out-values'], out: stored, say: '<strong>Then the GPU runs the code.</strong> The numbers <code>[1, 1]</code> ask for one block with one thread in it. The block goes to one SM, short for streaming multiprocessor. An SM is a group of cores, and one core there runs the thread. The thread stores 42 in <code>out[0]</code>.'},
    {from: 11, to: 11, show: [...all, 'copy', 'to-cpu'], mark: ['copy', 'copy-values'], out: stored, say: 'The array is copied back to the CPU’s memory, and <code>print</code> shows this copy. <code>values</code> still holds four zeros.'},
  ],
  after: `<p>Lines 1 and 2 load Numba, which translates Python functions for the GPU, and NumPy, which makes arrays.</p>
<h3>Inside the GPU</h3>
<ul>
<li><strong>Kernel:</strong> a function that runs on the GPU. Line 4, <code>@cuda.jit</code>, makes <code>store</code> a kernel.</li>
<li><strong>Thread:</strong> one run of the kernel. Threads are grouped in blocks.</li>
<li><strong>Core:</strong> a small part of the GPU that does the work of a thread.</li>
<li><strong>SM,</strong> short for streaming multiprocessor: a group of cores. The GPU gives each block to one SM.</li>
</ul>
<p class="small">The picture is simplified. A real GPU has more SMs, and each SM has more parts. Later lessons add them.</p>
<p class="takeaway"><strong>Remember:</strong> the GPU works on its own copy. Copy the result back before you print it.</p>`,
  tryIt: 'Change <code>[1, 1]</code> on line 10 to <code>[1, 4]</code>, so that four threads run the kernel. Run the program again. Output does not change, because all four threads store 42 in the same place. In the next lesson each thread gets a place of its own.',
  fix: {
    goal: 'The kernel in this program stores 7 in the third place, but Output shows <code>[0 0 0 0]</code>. Change one line, so that the program shows the GPU’s result.',
    program: program('print(values)', 'out[2] = 7'), wanted: '[0 0 7 0]',
    hints: ['Look at line 11. Which array did the kernel change: <code>values</code> or <code>out</code>?', 'The kernel changed <code>out</code>, in the GPU’s memory. Line 11 has to print a copy of <code>out</code>, and <code>out.copy_to_host()</code> makes this copy.'],
    solution: [['print(values)', 'print(out.copy_to_host())']],
    // The same program with another number: the output has to come from the kernel.
    again: {find: /out\[2\] = 7\b/, put: 'out[2] = 5', wanted: '[0 0 5 0]', words: 'Output shows the wanted text, but not the number that the kernel stored. Print the array that comes back from the GPU.'},
    pass: 'The program now copies <code>out</code> back from the GPU’s memory and prints the copy. <code>values</code> in the CPU’s memory never changed.',
  },
  done: 'You ran a kernel on a GPU and copied its result back.',
};
