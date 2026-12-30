// SPDX-License-Identifier: MIT
import {gpusPicture, carry} from '../gpus.mjs';
const ONES = [1, 1, 1, 1], HALF = [2, 3, 3, 2], EMPTY = ['', '', '', ''];
const map = {gpus: 2, cpu: [{name: 'x', length: 8}], gpu: [[{name: 'a', length: 4}, {name: 'oa', length: 4}], [{name: 'b', length: 4}, {name: 'ob', length: 4}]]};
export default {
  id: 'edge-values', title: 'A neighbour on the other GPU',
  objective: 'See which threads need a value from the other GPU when the work is split.',
  topics: ['halo', 'stencil'],
  intro: `<p>The kernel <code>sum3</code> adds each value to its neighbours: the value before it and the value after it. The first and the last value have only one neighbour, so the two <code>if</code> lines skip a neighbour that is not there.</p>
<p>All eight values of <code>x</code> are 1. The program splits them over two GPUs, as before: GPU 0 adds up in the first half, and GPU 1 in the second half.</p>
<figure class="intro-picture">${gpusPicture(map, {values: {x: [...ONES, ...ONES]}}, 'The CPU’s memory holds x with eight ones. Below are GPU 0 and GPU 1, each with an empty memory of its own.')}
<figcaption>Eight ones, to be split over two GPUs.</figcaption></figure>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def sum3(v, out):
    i = cuda.grid(1)
    s = v[i]
    if i > 0:
        s += v[i - 1]
    if i < v.size - 1:
        s += v[i + 1]
    out[i] = s

x = np.ones(8, np.int64)
cuda.select_device(0)
a = cuda.to_device(x[:4])
oa = cuda.device_array_like(a)
sum3[1, 4](a, oa)
cuda.select_device(1)
b = cuda.to_device(x[4:])
ob = cuda.device_array_like(b)
sum3[1, 4](b, ob)
cuda.select_device(0)
y = oa.copy_to_host()
cuda.select_device(1)
z = ob.copy_to_host()
print(np.concatenate((y, z)))
`, look: [[16, 22]],
  question: 'On one GPU, the sums would be <code>[2 3 3 3 3 3 3 2]</code>. What will Output show with two GPUs?',
  choices: {A: '[2 3 3 3 3 3 3 2]', B: '[2 3 3 2 2 3 3 2]', C: '[2 3 3 3 2 3 3 3]'}, right: 'B',
  why: {
    A: '<strong>Not quite: it is B.</strong> Thread 3 on GPU 0 gets <code>a</code>, which has only four places. Thread 3 has no value after its own in <code>a</code>, so its sum is 2. Thread 0 on GPU 1 has no value before it in <code>b</code>.',
    C: '<strong>Not quite: it is B.</strong> <code>v.size</code> is the size of the array that the kernel gets, not the size of <code>x</code>. On each GPU that array has four places, so thread 3 skips the value after its own, and its sum is 2.',
    B: '<strong>Yes, B.</strong> Thread 3 on GPU 0 has no value after it in <code>a</code>, and thread 0 on GPU 1 has no value before it in <code>b</code>. So both sums are 2.',
    '': '<strong>The answer is B.</strong> Thread 3 on GPU 0 has no value after it in <code>a</code>, and thread 0 on GPU 1 has no value before it in <code>b</code>. So both sums are 2.',
  },
  mapIntro: 'Watch the two threads at the edge between the halves.',
  map,
  places: carry([
    {from: 14, to: 14, values: {x: [...ONES, ...ONES]}, marks: ['x'], say: 'The CPU’s memory gets eight ones.'},
    {from: 15, to: 17, on: 0, moves: ['cpu>0'], values: {a: ONES, oa: EMPTY}, marks: ['a'], say: 'GPU 0 gets the first half as <code>a</code>, and an array <code>oa</code> for the sums.'},
    {from: 18, to: 18, on: 0, runs: [0, 'sum3'], values: {oa: HALF}, marks: ['oa'], say: 'Thread 3 is at the end of <code>a</code>, its array on GPU 0. Its neighbour after it is in the other half, on GPU 1, so thread 3 adds only one neighbour.'},
    {from: 19, to: 21, on: 1, moves: ['cpu>1'], values: {b: ONES, ob: EMPTY}, marks: ['b'], say: 'GPU 1 gets the second half as <code>b</code>, and an array <code>ob</code> for the sums.'},
    {from: 22, to: 22, on: 1, runs: [1, 'sum3'], values: {ob: HALF}, marks: ['ob'], say: 'Thread 0 is at the start of <code>b</code>. Its neighbour before it is on GPU 0, so thread 0 adds only one neighbour.'},
    {from: 23, to: 27, on: 1, moves: ['0>cpu', '1>cpu'], say: 'The sums come back and are joined. The two sums in the middle are 2, and not 3.'},
  ]),
  after: `<h3>Why are the two sums in the middle wrong?</h3>
<p>On one GPU, place 3 has a neighbour after it, place 4. After the split, place 3 is the last place of <code>a</code> on GPU 0, and place 4 is the first place of <code>b</code> on GPU 1. Each GPU sees only its own half, so each of the two threads misses one neighbour.</p>
<p>To mend it, each GPU gets one value more: the neighbour across the edge. GPU 0 gets <code>x[:5]</code>, places 0 to 4, and GPU 1 gets <code>x[3:]</code>, places 3 to 7. This extra value is called a <strong>halo</strong>. Each GPU still keeps only the sums of its own four places.</p>
<p>A kernel in which each thread reads its own place and the places beside it is called a <strong>stencil</strong>.</p>
<p class="takeaway"><strong>Remember:</strong> when a thread needs its neighbours, the threads at the edge of a half need a value from the other half. Give each half that value too, as a halo.</p>`,
  tryIt: 'Change <code>np.ones(8, np.int64)</code> to <code>np.arange(1, 9)</code>. Which two sums are wrong now?',
  fix: {
    goal: 'This program already gives each GPU a halo: GPU 0 gets places 0 to 4 of <code>t</code>, and GPU 1 gets places 3 to 7. Each GPU should keep only the sums of its own four places. Output should show <code>[ 5  9 12 15 18 21 24 17]</code>. Change one line.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def near(v, out):
    i = cuda.grid(1)
    s = v[i]
    if i > 0:
        s += v[i - 1]
    if i < v.size - 1:
        s += v[i + 1]
    out[i] = s

t = np.arange(2, 10)
cuda.select_device(0)
a = cuda.to_device(t[:5])
oa = cuda.device_array_like(a)
near[1, 5](a, oa)
cuda.select_device(1)
b = cuda.to_device(t[3:])
ob = cuda.device_array_like(b)
near[1, 5](b, ob)
cuda.select_device(0)
y = oa.copy_to_host()
cuda.select_device(1)
z = ob.copy_to_host()
w = np.concatenate((y[:4], z[:4]))
print(w)
`, wanted: '[ 5  9 12 15 18 21 24 17]',
    hints: ['Place 0 of <code>z</code> holds the sum for place 3 of <code>t</code>. Which places of <code>t</code> do the four sums of <code>z[:4]</code> belong to?', 'GPU 0 already gives the sum for place 3. Which part of <code>z</code> holds the sums for places 4 to 7?'],
    solution: [['w = np.concatenate((y[:4], z[:4]))', 'w = np.concatenate((y[:4], z[1:]))']],
    again: {find: /np\.arange\(2, 10\)/, put: 'np.arange(5, 13)', wanted: '[11 18 21 24 27 30 33 23]', words: 'Output shows the wanted sums, but the program is wrong for other values. Let each GPU keep the sums of its own four places.'},
    pass: 'GPU 0 keeps the sums for places 0 to 3, and GPU 1 those for places 4 to 7. The halo gave each edge thread the neighbour that it needed.',
  },
  done: 'You can see which threads need a value from the other GPU, and give each half a halo.',
};
