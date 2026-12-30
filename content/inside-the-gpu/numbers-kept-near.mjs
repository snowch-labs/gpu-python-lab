// SPDX-License-Identifier: MIT
import {caches} from '../openings.mjs';
import {cachePicture} from '../cycles.mjs';

export default {
  id: 'numbers-kept-near', title: 'Numbers kept near',
  objective: 'Start the same kernel twice, and see where its numbers come from each time.',
  topics: ['cache'],
  intro: `<p>Numbers from the GPU’s memory take long to come to a thread. So a GPU has <strong>caches</strong>: small, fast stores on the way that keep a copy of what went past.</p>
<ul>
<li>Each SM, a group of cores, has a small one. It is called the L1 cache.</li>
<li>All SMs share a larger one, the L2 cache. It is nearer than the memory, but not as near as the L1 cache.</li>
</ul>
${caches('a', 'The places where a copy of <code>a</code> can stand. Before the first launch, all caches are empty.')}
<p>Lines 12 and 13 start the same kernel on the same numbers. Each launch has 32 threads. That is one warp, a group that runs each instruction together. The page runs both launches in the model GPU, a timing model of a small GPU, and counts the cycles, the ticks of the GPU’s clock.</p>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def double(a, out):
    i = cuda.grid(1)
    out[i] = a[i] * 2

a = np.ones(32, np.float32)
a = cuda.to_device(a)
out = cuda.device_array_like(a)
double[1, 32](a, out)
double[1, 32](a, out)
print(out.copy_to_host().sum())
`, look: [[7, 7], [12, 13]],
  question: 'The launch of line 12 takes about 790 cycles. How many does the same launch take in line 13?',
  choices: {A: 'about 790', B: 'about 560', C: 'about 20'}, right: 'B',
  why: {
    A: '<strong>Not quite: it is B.</strong> The first launch left a copy of the numbers in the L2 cache. The second launch gets them from there, and waits over 200 cycles less.',
    B: '<strong>Yes, B.</strong> The first launch left a copy of the numbers in the L2 cache. The second launch gets them from there, and waits over 200 cycles less.',
    C: '<strong>Not quite: it is B.</strong> The numbers are nearer now, in the L2 cache, but that is still outside the SM. The warp waits for them, only not as long.',
    '': '<strong>The answer is B.</strong> The first launch left a copy of the numbers in the L2 cache. The second launch gets them from there, and waits over 200 cycles less.',
  },
  cycles: {
    cards: [
      {picture: 'share', launch: 0, title: 'Line 12', say: 'The numbers come from the GPU’s memory.'},
      {picture: 'share', launch: 1, title: 'Line 13', say: 'The numbers come from the L2 cache. Only the wait for memory is shorter.'},
    ],
    shows: [/^[78]\d\d cycles$/, /^5\d\d cycles$/],
  },
  mapIntro: 'Watch where the numbers of <code>a</code> stand, and which way they come. The block may also run on the other SM.',
  map: {cycles: ({has, way, say}) => cachePicture({has, way}, say)},
  places: [
    {from: 10, to: 10, has: ['memory'], say: 'The copy puts the numbers of <code>a</code> in the GPU’s memory. The caches have nothing of them yet.'},
    {from: 12, to: 12, has: ['memory', 'L2', 0], way: [['memory', 'L2'], ['L2', 0]], say: 'The first launch reads <code>a[i]</code>. The L1 cache does not have it, and the L2 cache does not either. So the numbers come all the way from memory. Both caches keep a copy.'},
    {from: 13, to: 13, has: ['memory', 'L2'], more: true, say: 'A new launch begins. In this model GPU its L1 caches are empty, but the L2 cache still has the copy.'},
    {from: 13, to: 13, has: ['memory', 'L2', 1], way: [['L2', 1]], say: 'The second launch reads the same numbers. They come from the L2 cache, so the warp waits about 250 cycles and not about 470.'},
  ],
  after: `<h3>How long does a cache keep a number?</h3>
<p>A cache is small. When it is full, new numbers take the place of old ones. The L2 cache of this model GPU has room for about 65,000 numbers of 4 bytes. The memory of a GPU holds billions.</p>
<p>So a copy helps when a program reads the same numbers again soon. It does not help when much else was read in between.</p>
<p>You do not have to ask for this. The GPU fills its caches by itself, and Output is the same with them or without.</p>
<h3>On your own machine (optional)</h3>
<p>On a real GPU, NVIDIA’s profiler Nsight Compute reports, for each kernel, its time and why its warps waited.</p>
<p><a href="https://docs.nvidia.com/nsight-compute/">NVIDIA’s documentation of Nsight Compute</a></p>
<p class="takeaway"><strong>Remember:</strong> a cache keeps a copy of what was read last. Reading the same numbers again soon takes less time.</p>`,
  tryIt: 'Add a third launch below line 13, with the same line. The box shows two launches. Does the total for the second one change?',
  fix: {
    goal: 'This program multiplies the same 32 numbers by 2, by 3 and by 4. Output is right, but the loop copies the numbers to the GPU again before each launch. Each copy stands in a new place in memory, and the cache has nothing of it. Change lines 11 and 12, so that the program copies once. The three launches should take fewer than 2,100 cycles together.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def times(a, k, out):
    i = cuda.grid(1)
    out[i] = a[i] * k

v = np.arange(32)
out = cuda.to_device(v)
for k in (2, 3, 4):
    a = cuda.to_device(v)
    times[1, 32](a, k, out)
    print(out.copy_to_host()[:6])
`, wanted: '[ 0  2  4  6  8 10]\n[ 0  3  6  9 12 15]\n[ 0  4  8 12 16 20]',
    hints: ['Output should have three lines, one for each round of the loop: the numbers times 2, times 3 and times 4.', 'The launch and the print stay in the loop. Which line does not need to be there?'],
    cycles: {
      most: 2100,
      cards: [{picture: 'share', launch: 0, title: 'Launch 1'}, {picture: 'share', launch: 1, title: 'Launch 2'}, {picture: 'share', launch: 2, title: 'Launch 3'}],
      hints: ['Does the program still copy the numbers in each round? One copy before the loop is enough.', 'The launch and the print stay in the loop. Which line does not need to be there?'],
    },
    solution: [['for k in (2, 3, 4):\n    a = cuda.to_device(v)', 'a = cuda.to_device(v)\nfor k in (2, 3, 4):']],
    again: {find: /np\.arange\(32\)/, put: 'np.arange(32) + 1', wanted: '[ 2  4  6  8 10 12]\n[ 3  6  9 12 15 18]\n[ 4  8 12 16 20 24]', words: 'Output shows the wanted text, but not from the numbers in <code>v</code>. The page put other numbers there, and Output was wrong.'},
    pass: 'The first launch reads the numbers from memory. The other two find them in the L2 cache, and each waits over 200 cycles less.',
  },
  done: 'You know what a cache is, and why reading the same numbers again takes less time.',
};
