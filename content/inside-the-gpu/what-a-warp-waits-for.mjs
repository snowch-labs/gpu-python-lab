// SPDX-License-Identifier: MIT
import {warpAndMemory} from '../openings.mjs';
import {linePicture, row} from '../cycles.mjs';

// One warp, as the model GPU ran it. A run can take a few cycles more or fewer.
const steps = row('. F I M2 I4 V5 I V7 I V5 I2 V8 I V7 I M472 I V7 I2 E247');
export default {
  id: 'what-a-warp-waits-for', title: 'What a warp waits for',
  objective: 'Follow one warp from its first cycle to its last, and see what takes the time.',
  topics: ['cycle'],
  intro: `<p>A GPU has a clock, and all its parts work in time with it. One tick of the clock is a <strong>cycle</strong>.</p>
<p>The compiler turns each line of a kernel into small steps, called instructions: read a number, double it, store it. A warp is a group of 32 threads that run each instruction together. It starts at most one instruction in a cycle.</p>
<p>Here the page runs the kernel in the model GPU, a timing model of a small GPU, and counts its cycles. The model GPU runs blocks side by side. The simulated GPU, which runs the program and gives its Output, runs them one after another.</p>
<ul>
<li>Line 11 starts one block of 32 threads. That is one warp. It runs on an SM, a group of the GPU’s cores.</li>
<li>In line 7 each thread reads a number from the GPU’s memory, doubles it and stores it.</li>
</ul>
${warpAndMemory}`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def double(a):
    i = cuda.grid(1)
    a[i] = a[i] * 2

a = np.ones(32, np.float32)
a = cuda.to_device(a)
double[1, 32](a)
print(a.copy_to_host().sum())
`, look: [[6, 7], [11, 11]],
  question: 'The launch takes about 800 cycles. In how many of them does the warp start an instruction?',
  choices: {A: 'nearly all', B: 'about half', C: 'fewer than 20'}, right: 'C',
  why: {
    A: '<strong>Not quite: it is C.</strong> The kernel has only 14 instructions. In all other cycles the warp waits, most of all for the numbers from memory.',
    B: '<strong>Not quite: it is C.</strong> The kernel has only 14 instructions. In all other cycles the warp waits, most of all for the numbers from memory.',
    C: '<strong>Yes, C.</strong> The kernel has only 14 instructions. In all other cycles the warp waits, most of all for the numbers from memory.',
    '': '<strong>The answer is C.</strong> The kernel has only 14 instructions. In all other cycles the warp waits, most of all for the numbers from memory.',
  },
  cycles: {
    cards: [{picture: 'share', title: 'The warp of line 11', say: 'The bar has the cycles of each kind side by side. The warp starts 14 instructions, and waits for memory in more than half of the cycles.'}],
    shows: [/^[78]\d\d cycles$/],
  },
  mapIntro: 'Watch the warp from its first cycle to its last. A tall line is a cycle in which the warp starts an instruction.',
  map: {cycles: ({here, say}) => linePicture(steps, {here, label: say})},
  places: [
    {from: 11, to: 11, here: [0, 10], say: 'The block goes to an SM, and its 32 threads are one warp. The warp gets its first instructions. They read where the array <code>a</code> is.'},
    {from: 6, to: 6, here: [10, 46], say: 'The warp works out <code>i</code>, and then the place of <code>a[i]</code> in memory. An instruction often needs the result of the one before. Then the warp waits up to 8 cycles for it.'},
    {from: 7, to: 7, here: [46, 519], more: true, say: 'One instruction asks the GPU’s memory for the 32 numbers. They take about 470 cycles to come. The next instruction needs them, so the warp waits.'},
    {from: 7, to: 7, here: [519, 529], say: 'The numbers are there. One instruction doubles them, one stores them, and one ends the warp.'},
    {from: 11, to: 11, here: [529, 776], say: 'The warp has ended, but its 32 results are still on the way to memory. The launch ends when they are there.'},
  ],
  after: `<h3>Why does memory take so long?</h3>
<p>The cores that double a number are inside the SM. The GPU’s memory is outside, on chips of its own. A request goes out of the SM, waits for its place in memory, and comes back with the numbers.</p>
<p>In this model GPU a result inside the SM takes about 8 cycles, and numbers from memory take about 470. A real GPU has other numbers, but its memory is far away too.</p>
<h3>On your own machine (optional)</h3>
<p>On a real GPU, NVIDIA’s profiler Nsight Compute reports, for each kernel, its time and why its warps waited.</p>
<p><a href="https://docs.nvidia.com/nsight-compute/">NVIDIA’s documentation of Nsight Compute</a></p>
<p class="takeaway"><strong>Remember:</strong> a warp waits in most of its cycles, and most of all for memory.</p>`,
  tryIt: 'Change line 7 to <code>a[i] = i * 2</code>, so that the kernel reads no number. Which part of the bar goes away?',
  fix: {
    goal: 'This program copies 32 numbers in the opposite order. Output is right, but each thread reads memory twice: first <code>at[i]</code>, the place to read, and then the number there. So the warp waits for memory two times. Change line 7 so that each thread works out the place itself. The launch should take fewer than 1,000 cycles.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def turn(a, at, out):
    i = cuda.grid(1)
    out[i] = a[at[i]]

values = np.arange(32)
at = cuda.to_device(31 - values)
a = cuda.to_device(values)
out = cuda.device_array_like(a)
turn[1, 32](a, at, out)
r = out.copy_to_host()
print(r[:3], r[-3:])
`, wanted: '[31 30 29] [2 1 0]',
    hints: ['Output should show the numbers from the last one down: first 31 30 29, and at the end 2 1 0. Thread 0 needs the number at place 31, and thread 1 needs the one at place 30.', 'The place goes down by 1 when <code>i</code> goes up by 1, and it starts at 31.'],
    cycles: {
      most: 1000,
      cards: [{picture: 'share', title: 'The first warp'}],
      hints: ['Does line 7 still read a place from <code>at</code>? Line 10 shows how the places were made.', 'The place goes down by 1 when <code>i</code> goes up by 1, and it starts at 31.'],
    },
    solution: [['    out[i] = a[at[i]]', '    out[i] = a[31 - i]']],
    again: {find: /^a = cuda\.to_device\(values\)/m, put: 'a = cuda.to_device(values * 3)', wanted: '[93 90 87] [6 3 0]', words: 'Output shows the wanted text, but not from the numbers in <code>a</code>. The page put other numbers there, and Output was wrong.'},
    pass: 'The warp now waits for memory once and not twice. That saves about 500 cycles.',
  },
  done: 'You know what a warp waits for, and that memory takes most of the time.',
};
