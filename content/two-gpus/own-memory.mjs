// SPDX-License-Identifier: MIT
import {gpusPicture, carry} from '../gpus.mjs';
const X = [1, 2, 3, 4], TWICE = [2, 4, 6, 8];
const map = {gpus: 2, cpu: [{name: 'x', length: 4}], gpu: [[{name: 'a', length: 4}], [{name: 'b', length: 4}]]};
export default {
  id: 'own-memory', title: 'Each GPU has its own memory',
  objective: 'Choose a GPU, and see that an array stays in the memory of its GPU.',
  intro: `<p>A computer can have more than one GPU. Each GPU has a memory of its own. The call <code>cuda.select_device(n)</code> selects GPU number <code>n</code>. The copies and kernels after it go to that GPU, until the program selects another one.</p>
<p>This program copies the same values to GPU 0 as <code>a</code>, and to GPU 1 as <code>b</code>. Line 14 starts a kernel that doubles each value.</p>
<figure class="intro-picture">${gpusPicture(map, {values: {x: X}}, 'The CPU’s memory holds x with 1, 2, 3 and 4. Below are GPU 0 and GPU 1, each with an empty memory of its own.')}
<figcaption>Two GPUs, and a memory in each of them.</figcaption></figure>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def double(v):
    i = cuda.grid(1)
    v[i] = 2 * v[i]

x = np.array([1, 2, 3, 4])
cuda.select_device(0)
a = cuda.to_device(x)
cuda.select_device(1)
b = cuda.to_device(x)
double[1, 4](b)
print(b.copy_to_host())
cuda.select_device(0)
print(a.copy_to_host())
`, look: [[10, 14]],
  question: 'Line 14 starts the kernel with <code>b</code>. What will Output show?',
  choices: {A: '[2 4 6 8]\n[2 4 6 8]', B: '[2 4 6 8]\n[1 2 3 4]', C: '[1 2 3 4]\n[1 2 3 4]'}, right: 'B',
  why: {
    A: '<strong>Not quite: it is B.</strong> The GPUs do not share one memory. The kernel ran on GPU 1 and doubled <code>b</code>. The array <code>a</code> is in the memory of GPU 0, so it kept 1, 2, 3 and 4.',
    C: '<strong>Not quite: it is B.</strong> A kernel does not always run on GPU 0. It runs on the selected GPU, which is GPU 1 at line 14, so it doubles <code>b</code>.',
    B: '<strong>Yes, B.</strong> The kernel ran on GPU 1, the selected GPU, and doubled <code>b</code>. The array <code>a</code> is in the memory of GPU 0, so it kept its values.',
    '': '<strong>The answer is B.</strong> The kernel ran on GPU 1, the selected GPU, and doubled <code>b</code>. The array <code>a</code> is in the memory of GPU 0, so it kept its values.',
  },
  mapIntro: 'Watch which GPU is selected, and where each array is.',
  map,
  places: carry([
    {from: 9, to: 9, values: {x: X}, marks: ['x'], say: 'The CPU’s memory gets <code>x</code>.'},
    {from: 10, to: 11, on: 0, moves: ['cpu>0'], values: {a: X}, marks: ['a'], say: 'GPU 0 is selected, so the copy goes to the memory of GPU 0. That copy is <code>a</code>.'},
    {from: 12, to: 13, on: 1, moves: ['cpu>1'], values: {b: X}, marks: ['b'], say: 'Now GPU 1 is selected. The second copy, <code>b</code>, goes to the memory of GPU 1.'},
    {from: 14, to: 14, on: 1, runs: [1, 'double'], values: {b: TWICE}, marks: ['b'], say: 'The kernel runs on GPU 1, the selected GPU, and doubles each value of <code>b</code>. Nothing on GPU 0 changes.'},
    {from: 15, to: 15, on: 1, moves: ['1>cpu'], say: 'The doubled values of <code>b</code> come back to the CPU, and Output shows them.'},
    {from: 16, to: 17, on: 0, moves: ['0>cpu'], say: 'With GPU 0 selected again, <code>a</code> comes back. It still holds 1, 2, 3 and 4.'},
  ]),
  after: `<h3>Why did <code>a</code> keep its values?</h3>
<p>The two GPUs do not share a memory. A copy goes into the memory of the GPU that is selected at that line, and it stays there. So <code>a</code> and <code>b</code> are two arrays in two memories, with the same values at first.</p>
<p>A kernel also runs on the selected GPU. When the kernel doubled <code>b</code> on GPU 1, it did not reach <code>a</code> on GPU 0. Here a kernel can only use arrays in the memory of the selected GPU, and Output says so when it gets an array of the other GPU.</p>
<p>A copy back to the CPU with <code>copy_to_host</code> works whichever GPU is selected, because the address of each GPU array tells which GPU holds it. The programs here often select the GPU of the array first anyway, so that each line is easy to follow.</p>
<p>A real computer has a number for each GPU too, and the first one is GPU 0.</p>
<p class="takeaway"><strong>Remember:</strong> select a GPU before you copy to it or start a kernel on it. An array stays in the memory of the GPU that it was copied to.</p>`,
  tryIt: 'Change <code>double[1, 4](b)</code> to <code>double[1, 4](a)</code>. GPU 1 is still selected. What does Output say?',
  fix: {
    goal: 'A shop keeps its old prices on GPU 0 as <code>old</code>, and makes new prices, 5 higher, on GPU 1 as <code>new</code>. Output should show the old prices, <code>[20 35 50 15]</code>, and below them the new ones, <code>[25 40 55 20]</code>. Change one line.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def rise(p):
    i = cuda.grid(1)
    p[i] = p[i] + 5

shop = np.array([20, 35, 50, 15])
cuda.select_device(0)
old = cuda.to_device(shop)
cuda.select_device(1)
new = cuda.to_device(shop)
rise[1, 4](old)
print(old.copy_to_host())
print(new.copy_to_host())
`, wanted: '[20 35 50 15]\n[25 40 55 20]',
    hints: ['Which GPU is selected at line 14? And in the memory of which GPU is <code>old</code>?', 'A kernel can only use arrays of the selected GPU. Which array is in the memory of GPU 1, and should get the higher prices?'],
    solution: [['rise[1, 4](old)', 'rise[1, 4](new)']],
    again: {find: /20, 35, 50, 15/, put: '12, 8, 30, 41', wanted: '[12  8 30 41]\n[17 13 35 46]', words: 'Output shows the wanted prices, but the program is wrong for other prices. Let the kernel make the new prices from the old ones.'},
    pass: 'The kernel now runs on GPU 1 with <code>new</code>, an array in the memory of GPU 1. The old prices on GPU 0 stay as they were.',
  },
  done: 'You can select a GPU, and you know that each GPU has its own memory.',
};
