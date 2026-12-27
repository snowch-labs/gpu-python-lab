// SPDX-License-Identifier: MIT
import {gpusPicture, carry} from '../gpus.mjs';
const X = [1, 2, 3, 4, 5, 6, 7, 8], PA = [1, 2, 3, 4, 0], PB = [0, 5, 6, 7, 8];
const map = {gpus: 2, cpu: [{name: 'x', length: 8}], gpu: [[{name: 'a', length: 5}], [{name: 'b', length: 5}]]};
export default {
  id: 'trade-edges', title: 'Trade the edges between the GPUs',
  objective: 'Fill the halo of each GPU with the edge value of the other GPU, straight from GPU to GPU.',
  topics: ['halo exchange'],
  intro: `<p>Each GPU holds its half of <code>x</code> and one more place for a halo, which is 0 at first. GPU 0 needs the first value of GPU 1 in its halo, and GPU 1 needs the last value of GPU 0. The GPUs trade these two edge values with peer access, in both directions.</p>
<p>A slice of a GPU array, such as <code>d[2:3]</code>, names place 2 of the array <code>d</code> on the GPU. <code>copy_to_device</code> also works with slices.</p>
<figure class="intro-picture">${gpusPicture(map, {values: {x: X, a: PA, b: PB}}, 'GPU 0 holds a with 1, 2, 3, 4 and a halo of 0 at the end. GPU 1 holds b with a halo of 0 at the start, then 5, 6, 7 and 8.')}
<figcaption>Each half with an empty halo beside its edge.</figcaption></figure>`,
  program: `from numba import cuda
import numpy as np

x = np.arange(1, 9)
pa = np.concatenate((x[:4], [0]))
pb = np.concatenate(([0], x[4:]))
cuda.select_device(0)
a = cuda.to_device(pa)
g0 = cuda.current_context()
cuda.select_device(1)
b = cuda.to_device(pb)
g1 = cuda.current_context()
g1.enable_peer_access(g0.handle)
b[:1].copy_to_device(a[3:4])
cuda.select_device(0)
g0.enable_peer_access(g1.handle)
a[4:].copy_to_device(b[1:2])
print(a.copy_to_host())
cuda.select_device(1)
print(b.copy_to_host())
`, look: [[14, 17]],
  question: 'Line 14 copies into the halo of <code>b</code>, and line 17 into the halo of <code>a</code>. What will Output show?',
  choices: {A: '[1 2 3 4 5]\n[4 5 6 7 8]', B: '[1 2 3 0 0]\n[0 0 6 7 8]', C: '[1 2 3 4 0]\n[0 5 6 7 8]'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> The halo of <code>b</code> got 4, the last value of GPU 0. The halo of <code>a</code> got 5, the first value of GPU 1.',
    B: '<strong>Not quite: it is A.</strong> B has each copy the wrong way round. <code>b[:1].copy_to_device(a[3:4])</code> copies into <code>b[:1]</code>, from <code>a[3:4]</code>. So the halo of <code>b</code> gets 4, and line 17 gives the halo of <code>a</code> the value 5.',
    C: '<strong>Not quite: it is A.</strong> A slice of a GPU array is a part of that array, and not a new array. The copy into <code>b[:1]</code> changes place 0 of <code>b</code> itself.',
    '': '<strong>The answer is A.</strong> The halo of <code>b</code> got 4, the last value of GPU 0. The halo of <code>a</code> got 5, the first value of GPU 1.',
  },
  mapIntro: 'Watch the two edge values cross between the GPUs.',
  map,
  places: carry([
    {from: 4, to: 6, values: {x: X}, marks: ['x'], say: '<code>pa</code> is the first half with a 0 after it, and <code>pb</code> is a 0 before the second half.'},
    {from: 7, to: 9, on: 0, moves: ['cpu>0'], values: {a: PA}, marks: ['a'], say: 'GPU 0 gets <code>pa</code> as <code>a</code>. Place 4 is its halo, still 0.'},
    {from: 10, to: 11, on: 1, moves: ['cpu>1'], values: {b: PB}, marks: ['b'], say: 'GPU 1 gets <code>pb</code> as <code>b</code>. Place 0 is its halo, still 0.'},
    {from: 12, to: 14, on: 1, moves: ['0>1'], values: {b: [4, 5, 6, 7, 8]}, marks: ['b'], say: 'GPU 1 gets peer access to GPU 0. Then place 3 of <code>a</code>, the value 4, goes straight into the halo of <code>b</code>.'},
    {from: 15, to: 17, on: 0, moves: ['1>0'], values: {a: [1, 2, 3, 4, 5]}, marks: ['a'], say: 'With GPU 0 selected, GPU 0 gets peer access to GPU 1. Then place 1 of <code>b</code>, the value 5, goes into the halo of <code>a</code>.'},
    {from: 18, to: 20, on: 1, moves: ['0>cpu', '1>cpu'], say: 'Output shows both arrays, each with the edge value of the other GPU in its halo.'},
  ]),
  after: `<h3>Why trade between the GPUs?</h3>
<p>In the lesson before, the halos came from the CPU. That works while the values on the CPU are the newest ones. Often the GPUs change their values, for example in rounds of a kernel. Then the newest edge values are only on the other GPU, and the GPUs trade them after each round.</p>
<p>Peer access has a direction. Line 13 lets GPU 1 read the memory of GPU 0, and line 16 lets GPU 0 read the memory of GPU 1. Each call is made with the GPU selected that gets the copy.</p>
<p>The trade moved two values, one in each direction. The rest of each half stayed where it was.</p>
<p>This trade is called a <strong>halo exchange</strong>.</p>
<p class="takeaway"><strong>Remember:</strong> to trade edges, copy the edge value of each GPU into the halo of the other one. Each GPU needs peer access to read the other.</p>`,
  tryIt: 'Change <code>x = np.arange(1, 9)</code> to <code>x = np.arange(11, 19)</code>. Which values cross now?',
  fix: {
    goal: 'Now <code>x</code> has ten values, so each GPU holds five and a halo. Each GPU first doubles its values. Then the GPUs trade edges, and <code>sum3</code> adds each value to its neighbours. Output should show the sums of the doubled values: <code>[ 6 12 18 24 30 36 42 48 54 38]</code>. Change one line.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def double(v):
    i = cuda.grid(1)
    v[i] = 2 * v[i]

@cuda.jit
def sum3(v, out):
    i = cuda.grid(1)
    s = v[i]
    if i > 0:
        s += v[i - 1]
    if i < v.size - 1:
        s += v[i + 1]
    out[i] = s

x = np.arange(1, 11)
pa = np.concatenate((x[:5], [0]))
pb = np.concatenate(([0], x[5:]))
cuda.select_device(0)
a = cuda.to_device(pa)
double[1, 6](a)
g0 = cuda.current_context()
cuda.select_device(1)
b = cuda.to_device(pb)
double[1, 6](b)
g1 = cuda.current_context()
g1.enable_peer_access(g0.handle)
b[:1].copy_to_device(a[:1])
cuda.select_device(0)
g0.enable_peer_access(g1.handle)
a[5:].copy_to_device(b[1:2])
oa = cuda.device_array_like(a)
sum3[1, 6](a, oa)
cuda.select_device(1)
ob = cuda.device_array_like(b)
sum3[1, 6](b, ob)
y = oa.copy_to_host()
z = ob.copy_to_host()
w = np.concatenate((y[:5], z[1:]))
print(w)
`, wanted: '[ 6 12 18 24 30 36 42 48 54 38]',
    hints: ['Look at the sums at the edge between the halves. Which value of <code>a</code> should the halo of <code>b</code> get?', 'The halo of <code>b</code> needs the last value of GPU 0, which is at place 4 of <code>a</code>. Which slice of <code>a</code> does line 31 copy?'],
    solution: [['b[:1].copy_to_device(a[:1])', 'b[:1].copy_to_device(a[4:5])']],
    again: {find: /np\.arange\(1, 11\)/, put: 'np.arange(3, 13)', wanted: '[14 24 30 36 42 48 54 60 66 46]', words: 'Output shows the wanted sums, but the program is wrong for other values. Let the halo of <code>b</code> get the last value of GPU 0.'},
    pass: 'The halo of <code>b</code> now gets the doubled last value of GPU 0. The value on the CPU was still the old one, so only a trade between the GPUs gives the halo the new value.',
  },
  done: 'You can trade the edge values of two GPUs, straight from GPU to GPU.',
};
