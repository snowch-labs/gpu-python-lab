// SPDX-License-Identifier: MIT
import {gpusPicture, carry} from '../gpus.mjs';
const X = [1, 2, 3, 4], TWICE = [2, 4, 6, 8];
const map = {gpus: 2, cpu: [{name: 'x', length: 4}], gpu: [[{name: 'a', length: 4}], [{name: 'b', length: 4}]]};
export default {
  id: 'gpu-to-gpu', title: 'Copy from one GPU to the other',
  objective: 'Copy an array straight from the memory of GPU 0 into the memory of GPU 1.',
  topics: ['peer access'],
  intro: `<p>A copy can go straight from one GPU to the other, without the CPU. For that, GPU 1 needs permission to read the memory of GPU 0. This permission is called peer access. Line 15 gives it: <code>cuda.current_context()</code> gives the state of the selected GPU, which Numba calls its context, and <code>.handle</code> names that context.</p>
<p>Line 17, <code>b.copy_to_device(a)</code>, copies the values of <code>a</code> on GPU 0 into <code>b</code> on GPU 1.</p>
<figure class="intro-picture">${gpusPicture(map, {values: {x: X, a: X}, on: 0}, 'The CPU’s memory holds x with 1, 2, 3 and 4. GPU 0 holds a copy of it, a. The memory of GPU 1 is empty.')}
<figcaption>The values are in the memory of GPU 0, and GPU 1 needs them.</figcaption></figure>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def double(v):
    i = cuda.grid(1)
    v[i] = 2 * v[i]

x = np.array([1, 2, 3, 4])
cuda.select_device(0)
a = cuda.to_device(x)
g0 = cuda.current_context()
cuda.select_device(1)
g1 = cuda.current_context()
g1.enable_peer_access(g0.handle)
b = cuda.device_array_like(a)
b.copy_to_device(a)
double[1, 4](b)
print(b.copy_to_host())
cuda.select_device(0)
print(a.copy_to_host())
`, look: [[15, 18]],
  question: 'Line 17 copies <code>a</code> into <code>b</code>, and line 18 doubles <code>b</code> on GPU 1. What will Output show?',
  choices: {A: '[2 4 6 8]\n[2 4 6 8]', B: '[2 4 6 8]\n[1 2 3 4]', C: '[0 0 0 0]\n[0 0 0 0]'}, right: 'B',
  why: {
    A: '<strong>Not quite: it is B.</strong> Peer access lets the copy go straight, but <code>b</code> is still an array of its own on GPU 1. Doubling <code>b</code> does not change <code>a</code>.',
    B: '<strong>Yes, B.</strong> The copy put 1, 2, 3 and 4 into <code>b</code>, and the kernel doubled them. The array <code>a</code> on GPU 0 kept its values.',
    C: '<strong>Not quite: it is B.</strong> <code>b.copy_to_device(a)</code> copies into <code>b</code>, from <code>a</code>, and not the other way. So <code>b</code> gets 1, 2, 3 and 4 before the kernel doubles them, and <code>a</code> keeps its values.',
    '': '<strong>The answer is B.</strong> The copy put 1, 2, 3 and 4 into <code>b</code>, and the kernel doubled them. The array <code>a</code> on GPU 0 kept its values.',
  },
  mapIntro: 'Watch the route that the values take from GPU 0 to GPU 1.',
  map,
  places: carry([
    {from: 9, to: 11, on: 0, moves: ['cpu>0'], values: {x: X, a: X}, marks: ['a'], say: 'GPU 0 is selected, and <code>a</code>, a copy of <code>x</code>, goes into its memory.'},
    {from: 12, to: 15, on: 1, say: 'Lines 12 and 14 keep the contexts of both GPUs. Line 15 lets GPU 1, now selected, read the memory of GPU 0.'},
    {from: 16, to: 16, on: 1, values: {b: ['', '', '', '']}, marks: ['b'], say: 'An array <code>b</code> of the same length is made in the memory of GPU 1. Its values are not set yet.'},
    {from: 17, to: 17, on: 1, moves: ['0>1'], values: {b: X}, marks: ['b'], say: 'The values of <code>a</code> go straight from GPU 0 into <code>b</code> on GPU 1. They do not pass the CPU.'},
    {from: 18, to: 18, on: 1, runs: [1, 'double'], values: {b: TWICE}, marks: ['b'], say: 'The kernel doubles <code>b</code> on GPU 1. The array <code>a</code> on GPU 0 does not change.'},
    {from: 19, to: 21, on: 0, moves: ['1>cpu', '0>cpu'], say: 'Output shows <code>b</code>, then <code>a</code>, which still holds 1, 2, 3 and 4.'},
  ]),
  after: `<h3>What did peer access change?</h3>
<p>It changed the route of the copy, and nothing else. The values went straight from the memory of GPU 0 into the memory of GPU 1. After the copy there are two arrays, one on each GPU, so doubling <code>b</code> did not change <code>a</code>.</p>
<p>Without peer access the values take a longer route, through the CPU: one copy from GPU 0 to the CPU, and one from the CPU to GPU 1. That is two copies in place of one.</p>
<p>In a real computer, two GPUs are joined by a fast link of their own, or by the same connection that leads to the CPU. The simulated GPUs have no real link, so this page does not give a time. It counts the copies, and the values in them.</p>
<p class="takeaway"><strong>Remember:</strong> with peer access, a copy goes straight from one GPU into the other. The copy is a new array: changing it does not change the first one.</p>`,
  tryIt: 'Put <code>#</code> at the start of line 15, so that Python skips it. What does Output say?',
  fix: {
    goal: 'GPU 0 adds 1 to each value of <code>src</code>. GPU 1 should get a copy of the result in <code>dst</code>, straight from GPU 0. Output should show <code>[ 8  4 10  6]</code>. Change one line.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def add_one(n):
    i = cuda.grid(1)
    n[i] = n[i] + 1

v = np.array([7, 3, 9, 5])
cuda.select_device(0)
src = cuda.to_device(v)
add_one[1, 4](src)
c0 = cuda.current_context()
cuda.select_device(1)
c1 = cuda.current_context()
c1.enable_peer_access(c0.handle)
dst = cuda.device_array_like(src)
src.copy_to_device(dst)
print(dst.copy_to_host())
`, wanted: '[ 8  4 10  6]',
    hints: ['Line 18 copies between two arrays. Into which array does it copy, and from which one?', '<code>p.copy_to_device(q)</code> copies the values of <code>q</code> into <code>p</code>. Which array should get the values?'],
    solution: [['src.copy_to_device(dst)', 'dst.copy_to_device(src)']],
    again: {find: /7, 3, 9, 5/, put: '2, 6, 1, 4', wanted: '[3 7 2 5]', words: 'Output shows the wanted values, but the program is wrong for other values. Let GPU 1 get the copy from GPU 0.'},
    pass: 'The values now go from <code>src</code> on GPU 0 into <code>dst</code> on GPU 1. GPU 1 has peer access to GPU 0, so the copy goes straight.',
  },
  done: 'You can copy an array straight from one GPU into the other, with peer access.',
};
