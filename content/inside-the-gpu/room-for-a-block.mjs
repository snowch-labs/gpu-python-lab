// SPDX-License-Identifier: MIT
import {blocksAndRoom} from '../openings.mjs';
import {blocksPicture} from '../cycles.mjs';
import {sharedFault} from '../shared-places.mjs';

// The launch as the model GPU ran it. Which SM gets the first block can differ.
const launch = {cycles: 2740, blocks: [[0, 0, 1, 1328], [1, 1, 1, 1375], [2, 0, 2, 1319], [3, 1, 2, 1384], [4, 0, 1320, 2568], [5, 0, 1329, 2607], [6, 1, 1376, 2739], [7, 1, 1385, 2738]]
  .map(([block, sm, start, end]) => ({block, sm, start, end}))};
export default {
  id: 'room-for-a-block', title: 'Room for a block',
  objective: 'See which blocks of a launch run at the same time, and which wait for room on an SM.',
  topics: ['occupancy', 'register'],
  intro: `<p>The threads of a launch come in blocks. The GPU gives each block to an SM, a group of cores that runs all threads of the block. A block stays on its SM until its last thread has ended.</p>
<p>An SM can hold several blocks at the same time, but it has room for only so many threads. This page runs the kernel in the model GPU, a timing model of a small GPU:</p>
<ul>
<li>The model GPU has 2 SMs, and each has room for 2,048 threads.</li>
<li>Line 11 starts 8 blocks of 1,024 threads.</li>
</ul>
${blocksAndRoom}
<p>The model GPU counts cycles, the ticks of the GPU’s clock.</p>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def double(a):
    i = cuda.grid(1)
    a[i] = a[i] * 2

a = np.ones(8192, np.float32)
a = cuda.to_device(a)
double[8, 1024](a)
print(a.copy_to_host().sum())
`, look: [[11, 11]],
  question: 'How many of the 8 blocks can start at once?',
  choices: {A: '2', B: '4', C: '8'}, right: 'B',
  why: {
    A: '<strong>Not quite: it is B.</strong> An SM has room for 2,048 threads, so it holds 2 blocks of 1,024. The 2 SMs hold 4 blocks. The other 4 blocks wait until one of these has ended.',
    B: '<strong>Yes, B.</strong> An SM has room for 2,048 threads, so it holds 2 blocks of 1,024. The 2 SMs hold 4 blocks. The other 4 blocks wait until one of these has ended.',
    C: '<strong>Not quite: it is B.</strong> The 2 SMs have room for 4,096 threads together, and that is 4 blocks of 1,024. The other 4 blocks wait until one of these has ended.',
    '': '<strong>The answer is B.</strong> An SM has room for 2,048 threads, so it holds 2 blocks of 1,024. The 2 SMs hold 4 blocks. The other 4 blocks wait until one of these has ended.',
  },
  cycles: {
    cards: [{picture: 'blocks', title: 'double[8, 1024]', say: 'Each bar is a block, from its first cycle to its last. Two rows for each SM: it holds 2 blocks at a time.'}],
    shows: [/^2,\d\d\d cycles$/],
  },
  mapIntro: 'Watch where the 8 blocks run. Each SM has two rows, because it has room for two blocks. In your run, the first block may be on the other SM.',
  map: {cycles: ({at, say}) => blocksPicture(launch, {at, label: say})},
  places: [
    {from: 11, to: 11, at: 0, say: 'The launch has 8 blocks. No block has started yet. A dashed bar shows where a block will run.'},
    {from: 6, to: 7, at: 600, more: true, say: 'Blocks 0 to 3 have started, two on each SM. Now both SMs are full, and blocks 4 to 7 wait.'},
    {from: 6, to: 7, at: 1350, more: true, say: 'Blocks 0 and 2 have ended, so SM 0 has room again. Blocks 4 and 5 start there at once. SM 1 still runs blocks 1 and 3.'},
    {from: 6, to: 7, at: 2000, say: 'Blocks 1 and 3 have ended too. The last two blocks run on SM 1.'},
    {from: 12, to: 12, at: 2740, say: 'All blocks have ended. The launch took about twice as long as one block, because the blocks ran in two rounds.'},
  ],
  after: `<h3>What takes up room on an SM?</h3>
<p>Each block needs three things on its SM, and keeps them until it ends:</p>
<ul>
<li>places for its threads</li>
<li><strong>registers</strong>, the small and fast places where each thread keeps the numbers it works with</li>
<li>shared memory, the small memory that the threads of one block share, if the kernel asks for it</li>
</ul>
<p>When one of these is used up, the next block waits. A real GPU works like this too, but it has more SMs and other sizes.</p>
<p>So the order of the blocks is not yours to choose. A block may start only after another one has ended. That is why a kernel must not let one block wait for another.</p>
<p>The part of an SM’s places for threads that is in use is called its <strong>occupancy</strong>.</p>
<h3>On your own machine (optional)</h3>
<p>On a real GPU, NVIDIA’s profiler Nsight Compute reports, for each kernel, its time and why its warps waited.</p>
<p><a href="https://docs.nvidia.com/nsight-compute/">NVIDIA’s documentation of Nsight Compute</a></p>
<p class="takeaway"><strong>Remember:</strong> a block starts only when an SM has room for it, and it keeps that room until it ends.</p>`,
  tryIt: 'Change line 11 to <code>double[5, 1024](a)</code>. How long does the last block wait before it starts?',
  fix: {
    goal: 'This program turns around each group of 64 numbers, with one block for each group. Output is right, but each block asks for 8,192 places of shared memory and uses only 64. Shared memory is the small memory that the threads of one block share. An SM of the model GPU has room for 5 such blocks, so 6 of the 16 blocks wait. Change line 7, so that a block asks for just as many as it uses. The launch should take fewer than 1,300 cycles.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def turn(a, out):
    s = cuda.shared.array(
        8192, np.int32)
    t = cuda.threadIdx.x
    i = cuda.grid(1)
    s[t] = a[i]
    cuda.syncthreads()
    out[i] = s[63 - t]

a = np.arange(1024)
a = cuda.to_device(a)
out = cuda.device_array_like(a)
turn[16, 64](a, out)
r = out.copy_to_host()
print(r[:3], r[-3:])
`, wanted: '[63 62 61] [962 961 960]',
    hints: ['Output should show the start of the first group and the end of the last one: 63 62 61, and 962 961 960. Each of the 64 threads of a block needs a place of its own in <code>s</code>.', 'Each block has 64 threads, and each thread stores one number in <code>s</code>. So the block needs that many places.'],
    cycles: {
      most: 1300,
      refuse: source => sharedFault(source, 64),
      cards: [{picture: 'blocks', title: 'The blocks'}],
      hints: ['Some blocks still wait for room. How many places of <code>s</code> do the 64 threads of a block use?', 'Each block has 64 threads, and each thread stores one number in <code>s</code>. So the block needs that many places.'],
    },
    solution: [['        8192, np.int32)', '        64, np.int32)']],
    again: {find: /np\.arange\(1024\)/, put: 'np.arange(1024) * 2', wanted: '[126 124 122] [1924 1922 1920]', words: 'Output shows the wanted text, but not from the numbers in <code>a</code>. The page put other numbers there, and Output was wrong.'},
    pass: 'Each block now asks only for what it uses, so all 16 blocks have room at once and none waits.',
  },
  done: 'You know when a block starts, and what takes up room on an SM.',
};
