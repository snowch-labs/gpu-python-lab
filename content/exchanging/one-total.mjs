// SPDX-License-Identifier: MIT
import {gpusPicture, carry} from '../gpus.mjs';
const map = {gpus: 2, cpu: [], gpu: [[{name: 't0', length: 1}, {name: 'r0', length: 1}], [{name: 't1', length: 1}, {name: 'r1', length: 1}]]};
export default {
  id: 'one-total', title: 'Share one total',
  objective: 'Give both GPUs the total of all values, from the part sum of each GPU.',
  topics: ['all-reduce'],
  intro: `<p>Two GPUs have added up eight values, each GPU its own half. The part sum of GPU 0 is 10, in <code>t0</code>, and the part sum of GPU 1 is 26, in <code>t1</code>. Now both GPUs need the total of all eight values. When every GPU ends with the same total, this is called an <strong>all-reduce</strong>.</p>
<p>Each GPU gets the part sum of the other GPU, straight with peer access, in a small array: <code>r0</code> on GPU 0 and <code>r1</code> on GPU 1. Then the kernel <code>add</code> adds that part sum to the part sum of its own GPU.</p>
<figure class="intro-picture">${gpusPicture(map, {values: {t0: [10], t1: [26]}}, 'GPU 0 holds t0 with 10. GPU 1 holds t1 with 26.')}
<figcaption>Each GPU has the part sum of its own half.</figcaption></figure>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def add(t, r):
    t[0] = t[0] + r[0]

cuda.select_device(0)
t0 = cuda.to_device(np.array([10]))
g0 = cuda.current_context()
cuda.select_device(1)
t1 = cuda.to_device(np.array([26]))
g1 = cuda.current_context()
g1.enable_peer_access(g0.handle)
r1 = cuda.device_array_like(t1)
r1.copy_to_device(t0)
cuda.select_device(0)
g0.enable_peer_access(g1.handle)
r0 = cuda.device_array_like(t0)
r0.copy_to_device(t1)
add[1, 1](t0, r0)
cuda.select_device(1)
add[1, 1](t1, r1)
print(t0.copy_to_host())
print(t1.copy_to_host())
`, look: [[16, 23]],
  question: 'Lines 21 and 23 start the kernel <code>add</code>. What will Output show?',
  choices: {A: '[36]\n[36]', B: '[36]\n[26]', C: '[36]\n[62]'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> Each GPU got the part sum of the other one and added it to its own: 10 + 26 on GPU 0, and 26 + 10 on GPU 1.',
    B: '<strong>Not quite: it is A.</strong> Both GPUs add. Line 16 gave GPU 1 the part sum of GPU 0, and line 23 adds that 10 to <code>t1</code>. So GPU 1 has the total too.',
    C: '<strong>Not quite: it is A.</strong> Line 16 copied 10 into <code>r1</code> before GPU 0 added. A copy is not linked to the array that it came from, so <code>r1</code> keeps 10, and GPU 1 gets 26 + 10.',
    '': '<strong>The answer is A.</strong> Each GPU got the part sum of the other one and added it to its own: 10 + 26 on GPU 0, and 26 + 10 on GPU 1.',
  },
  mapIntro: 'Watch the two part sums cross, and then the two additions.',
  map,
  places: carry([
    {from: 8, to: 12, on: 1, values: {t0: [10], t1: [26]}, marks: ['t0', 't1'], say: 'Each GPU holds its part sum: 10 on GPU 0, and 26 on GPU 1.'},
    {from: 13, to: 16, on: 1, moves: ['0>1'], values: {r1: [10]}, marks: ['r1'], say: 'GPU 1 gets peer access to GPU 0, and the part sum 10 goes straight into <code>r1</code>.'},
    {from: 17, to: 20, on: 0, moves: ['1>0'], values: {r0: [26]}, marks: ['r0'], say: 'With GPU 0 selected, GPU 0 gets peer access to GPU 1, and the part sum 26 goes into <code>r0</code>.'},
    {from: 21, to: 21, on: 0, runs: [0, 'add'], values: {t0: [36]}, marks: ['t0'], say: 'GPU 0 adds 26 to its 10.'},
    {from: 22, to: 23, on: 1, runs: [1, 'add'], values: {t1: [36]}, marks: ['t1'], say: 'GPU 1 adds 10 to its 26. Its <code>r1</code> still holds 10, the value that line 16 copied.'},
    {from: 24, to: 25, on: 1, moves: ['0>cpu', '1>cpu'], say: 'Both GPUs hold the total, 36.'},
  ]),
  after: `<h3>Why do both GPUs need the total?</h3>
<p>Often each GPU goes on working with the total, for example to compare each of its own values with the mean. With the total on both GPUs, neither GPU has to wait for the CPU.</p>
<p>The order matters. Both part sums crossed before either GPU added. If GPU 0 had added first and GPU 1 copied <code>t0</code> after that, GPU 1 would get 36 in place of 10, and add too much.</p>
<p>With two GPUs, an all-reduce is two copies, one in each direction, and two additions. Real programs often use a library for this, such as NVIDIA’s NCCL. With more GPUs, it can pass the parts round in a ring. The idea stays the same: in the end, every GPU has the same total.</p>
<p><a href="https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/">NVIDIA’s documentation of NCCL</a></p>
<p class="takeaway"><strong>Remember:</strong> in an all-reduce each GPU gets the part sums of the others and adds them to its own. Let all part sums cross before any GPU adds.</p>`,
  tryIt: 'Change <code>np.array([26])</code> to <code>np.array([5])</code>. Which total do both GPUs get now?',
  fix: {
    goal: 'Each GPU adds up its half of <code>x</code> with <code>cuda.atomic.add</code>. Then both GPUs should hold the total of all eight values. Output should show <code>[44]</code> twice. Change one line.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def part(v, t):
    i = cuda.grid(1)
    cuda.atomic.add(t, 0, v[i])

@cuda.jit
def add(t, r):
    t[0] = t[0] + r[0]

x = np.array([3, 8, 1, 6,
              9, 2, 7, 8])
z = np.zeros(1, np.int64)
cuda.select_device(0)
a = cuda.to_device(x[:4])
s0 = cuda.to_device(z)
part[1, 4](a, s0)
g0 = cuda.current_context()
cuda.select_device(1)
b = cuda.to_device(x[4:])
s1 = cuda.to_device(z)
part[1, 4](b, s1)
g1 = cuda.current_context()
g1.enable_peer_access(g0.handle)
q1 = cuda.device_array_like(s1)
q1.copy_to_device(s1)
cuda.select_device(0)
g0.enable_peer_access(g1.handle)
q0 = cuda.device_array_like(s0)
q0.copy_to_device(s1)
add[1, 1](s0, q0)
cuda.select_device(1)
add[1, 1](s1, q1)
print(s0.copy_to_host())
print(s1.copy_to_host())
`, wanted: '[44]\n[44]',
    hints: ['Which part sum should GPU 1 get from the other GPU? Look at what line 28 copies into <code>q1</code>.', 'GPU 1 should get the part sum of GPU 0, which is in <code>s0</code>. From which array does line 28 copy?'],
    solution: [['q1.copy_to_device(s1)', 'q1.copy_to_device(s0)']],
    again: {find: /3, 8, 1, 6,/, put: '5, 1, 4, 2,', wanted: '[38]\n[38]', words: 'Output shows the wanted totals, but the program is wrong for other values. Let each GPU get the part sum of the other one.'},
    pass: 'GPU 1 now gets the part sum of GPU 0, and GPU 0 that of GPU 1. Both add, and both hold the total.',
  },
  done: 'You can give two GPUs the same total, with an all-reduce by hand.',
};
