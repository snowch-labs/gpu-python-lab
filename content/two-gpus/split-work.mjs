// SPDX-License-Identifier: MIT
import {gpusPicture, carry} from '../gpus.mjs';
const X = [1, 2, 3, 4, 5, 6, 7, 8], FIRST = [1, 2, 3, 4], SECOND = [5, 6, 7, 8], SQ = v => v.map(k => k * k);
const map = {gpus: 2, cpu: [{name: 'x', length: 8}], gpu: [[{name: 'a', length: 4}], [{name: 'b', length: 4}]]};
export default {
  id: 'split-work', title: 'Split the work over two GPUs',
  objective: 'Give each GPU half of an array, and join the two halves of the result.',
  topics: ['multi-GPU'],
  intro: `<p>Two GPUs can share one job: each GPU works on half of the values. In Python, <code>x[:4]</code> is the part of <code>x</code> before place 4, and <code>x[4:]</code> is the part from place 4 to the end.</p>
<p>This program copies the first half of <code>x</code> to GPU 0 and the second half to GPU 1. On each GPU, four threads square the values. Thread 0 squares place 0 of its array. Line 20 joins the two halves into one array with <code>np.concatenate</code>.</p>
<figure class="intro-picture">${gpusPicture(map, {values: {x: X}}, 'The CPU’s memory holds x with the numbers 1 to 8. Below are GPU 0 and GPU 1, each with an empty memory of its own.')}
<figcaption>Eight values in the CPU’s memory, and two GPUs.</figcaption></figure>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def square(v):
    i = cuda.grid(1)
    v[i] = v[i] * v[i]

x = np.arange(1, 9)
cuda.select_device(0)
a = cuda.to_device(x[:4])
square[1, 4](a)
cuda.select_device(1)
b = cuda.to_device(x[4:])
square[1, 4](b)
cuda.select_device(0)
y = a.copy_to_host()
cuda.select_device(1)
z = b.copy_to_host()
print(np.concatenate((y, z)))
`, look: [[11, 15]],
  question: 'Lines 12 and 15 start the same kernel on both GPUs, and on both of them thread 0 squares place 0. What will Output show?',
  choices: {A: '[ 1  4  9 16 25 36 49 64]', B: '[ 1  4  9 16  1  4  9 16]', C: '[ 1  4  9 16  5  6  7  8]'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> Place 0 of <code>b</code> holds 5, the first value of the second half. So thread 0 on GPU 1 squares 5, and each GPU does its half.',
    B: '<strong>Not quite: it is A.</strong> Thread 0 on GPU 1 squares place 0 of <code>b</code>, and not of <code>x</code>. Place 0 of <code>b</code> holds 5, the first value of the second half.',
    C: '<strong>Not quite: it is A.</strong> GPU 1 does its half too. Line 15 starts the kernel on GPU 1, and it squares the four values of <code>b</code>.',
    '': '<strong>The answer is A.</strong> Place 0 of <code>b</code> holds 5, the first value of the second half. So thread 0 on GPU 1 squares 5, and each GPU does its half.',
  },
  mapIntro: 'Watch which half of <code>x</code> goes to each GPU.',
  map,
  places: carry([
    {from: 9, to: 9, values: {x: X}, marks: ['x'], say: 'This makes the numbers from 1 up to 9, without 9, so <code>x</code> holds eight values.'},
    {from: 10, to: 11, on: 0, moves: ['cpu>0'], values: {a: FIRST}, marks: ['a'], say: 'GPU 0 gets the first half, 1 to 4, as <code>a</code>.'},
    {from: 12, to: 12, on: 0, runs: [0, 'square'], values: {a: SQ(FIRST)}, marks: ['a'], say: 'Four threads on GPU 0 square the four values of <code>a</code>.'},
    {from: 13, to: 14, on: 1, moves: ['cpu>1'], values: {b: SECOND}, marks: ['b'], say: 'GPU 1 gets the second half, 5 to 8, as <code>b</code>. In <code>b</code> the value 5 is at place 0.'},
    {from: 15, to: 15, on: 1, runs: [1, 'square'], values: {b: SQ(SECOND)}, marks: ['b'], say: 'Four threads on GPU 1 square the four values of <code>b</code>. Thread 0 squares 5.'},
    {from: 16, to: 19, on: 1, moves: ['0>cpu', '1>cpu'], say: 'Both halves come back to the CPU: <code>y</code> from GPU 0 and <code>z</code> from GPU 1.'},
  ]),
  after: `<h3>Why did each GPU do the right half?</h3>
<p>Each GPU got an array of its own, with four values. In <code>b</code> the value 5 is at place 0, so thread 0 on GPU 1 squares 5. The kernel needs no change: it squares the places of whatever array it gets.</p>
<p>Line 20 joins the two halves. <code>np.concatenate((y, z))</code> makes one NumPy array: first the values of <code>y</code>, then those of <code>z</code>.</p>
<p>On a real computer the two GPUs work at the same time, so the job can take about half as long. The simulated GPUs run one after the other, so this page cannot show that time. It can show that each GPU did half of the work.</p>
<p>A program that uses more than one GPU is called a <strong>multi-GPU</strong> program.</p>
<p class="takeaway"><strong>Remember:</strong> to split the work, copy one part of the values to each GPU. Afterwards copy each part back and join the parts.</p>`,
  tryIt: 'Change <code>np.arange(1, 9)</code> to <code>np.arange(11, 19)</code>. Which value does thread 0 on GPU 1 square now?',
  fix: {
    goal: 'Four rooms have a temperature in °C, and the program changes each one to °F, on two GPUs with two rooms each. Output should show <code>[32 50 68 86]</code>. Change one line.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def to_f(t):
    i = cuda.grid(1)
    t[i] = t[i] * 9 // 5 + 32

c = np.array([0, 10, 20, 30])
cuda.select_device(0)
low = cuda.to_device(c[:2])
to_f[1, 2](low)
cuda.select_device(1)
high = cuda.to_device(c[:2])
to_f[1, 2](high)
cuda.select_device(0)
y = low.copy_to_host()
cuda.select_device(1)
z = high.copy_to_host()
print(np.concatenate((y, z)))
`, wanted: '[32 50 68 86]',
    hints: ['Look at the last two numbers in Output. Which values of <code>c</code> does line 14 copy to GPU 1?', 'GPU 1 should get the second half of <code>c</code>. Which part of <code>c</code> starts at place 2?'],
    solution: [['high = cuda.to_device(c[:2])', 'high = cuda.to_device(c[2:])']],
    again: {find: /0, 10, 20, 30\]/, put: '5, 15, 25, 35]', wanted: '[41 59 77 95]', words: 'Output shows the wanted temperatures, but the program is wrong for other rooms. Let each GPU change its own half of <code>c</code>.'},
    pass: 'GPU 0 changed the first two rooms and GPU 1 the last two, and the two halves were joined in order.',
  },
  done: 'You can split the work over two GPUs, and join the two parts of the result.',
};
