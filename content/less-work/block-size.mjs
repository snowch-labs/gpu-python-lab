// SPDX-License-Identifier: MIT
import {fullAndNearlyEmpty} from '../openings.mjs';
export default {
  id: 'block-size', title: 'The size of a block',
  objective: 'Count the warp steps of two launches, and choose the size of a block.',
  topics: ['block size'],
  intro: `<p>A warp runs one GPU instruction for all its threads at once. That is one warp step. Line 8 needs 3 of them: read, work out the double, and store. This count is for the instructions of line 8 alone. The other lines of the kernel have warp steps of their own.</p>
<p>A warp has room for 32 threads. A block of 8 threads still takes a whole warp, and the other 24 places stay empty.</p>
${fullAndNearlyEmpty}
<p>Both launches double the same 40 numbers: first in one block of 64 threads, then in 5 blocks of 8.</p>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def double(a, out):
    i = cuda.grid(1)
    if i < a.size:
        out[i] = a[i] * 2

a = np.ones(40, np.float32)
a = cuda.to_device(a)
out = cuda.device_array_like(a)
double[1, 64](a, out)
double[5, 8](a, out)
print(out.copy_to_host().sum())
`, look: [[13, 14]],
  question: 'Each warp that runs line 8 takes 3 warp steps there. How many warp steps does line 8 take in the launch of line 13, and in the launch of line 14?',
  choices: {A: '6 and 6', B: '6 and 15', C: '15 and 6'}, right: 'B',
  why: {
    A: '<strong>Not quite: it is B.</strong> Each block of 8 threads takes a warp of its own. So the second launch has 5 warps, and each of them takes 3 steps.',
    B: '<strong>Yes, B.</strong> 64 threads make 2 warps: 2 × 3 = 6 steps. 5 blocks of 8 make 5 warps, each with 24 empty places: 5 × 3 = 15 steps.',
    C: '<strong>Not quite: it is B.</strong> The launch of line 13 has 64 threads in 2 warps: 6 steps. The launch of line 14 has 5 warps of 8 threads: 15 steps.',
    '': '<strong>The answer is B.</strong> 64 threads make 2 warps: 2 × 3 = 6 steps. 5 blocks of 8 make 5 warps, each with 24 empty places: 5 × 3 = 15 steps.',
  },
  counts: {
    intro: 'Each row of 32 boxes is one warp on line 8. Filled: a thread at work. Open: a thread that waits at the <code>if</code>. Dashed: no thread.',
    cards: [
      {launch: 0, line: 8, picture: 'warps', title: 'double[1, 64]', say: '2 warps. 40 threads work, and 24 wait at the <code>if</code>.'},
      {launch: 1, line: 8, picture: 'warps', title: 'double[5, 8]', say: '5 warps of 8 threads. None waits, but 24 places of each warp stay empty.'},
    ],
    launches: ['double[1, 64]', 'double[5, 8]'], line: 8,
    summary: 'Line 8 in each launch, added up over its warp steps',
    columns: ['warpSteps'],
    shows: ['6 warp steps', '15 warp steps'],
  },
  mapIntro: 'Watch the warps of both launches on line 8.',
  map: {warps: true},
  places: [
    {from: 13, to: 13, lanes: [[32, 0], [32, 0]], steps: 0, say: 'The first launch starts one block of 64 threads. The GPU puts them in 2 warps of 32.'},
    {from: 7, to: 7, lanes: [[32, 0], [32, 0]], say: 'Threads 0 to 39 have a number to double. Threads 40 to 63 have none, because <code>a.size</code> is 40.'},
    {from: 8, to: 8, lanes: [[32, 0], [8, 24]], steps: 6, say: 'Warp 0 doubles 32 numbers. In warp 1, 8 threads work and 24 wait. Both warps take 3 steps: 6 steps.'},
    {from: 14, to: 14, lanes: [[8, 0], [8, 0], [8, 0], [8, 0], [8, 0]], steps: 0, say: 'The second launch starts 5 blocks of 8 threads. Each block gets a warp of its own, with 24 empty places.'},
    {from: 8, to: 8, lanes: [[8, 0], [8, 0], [8, 0], [8, 0], [8, 0]], steps: 15, say: 'No thread waits now. But 5 warps take 3 steps each: 15 steps for the same 40 numbers.'},
  ],
  after: `<h3>Why do 5 small blocks take more steps than 2 warps?</h3>
<p>The GPU works in warps, so a warp step costs the same with 8 threads or with 32. Blocks of 8 threads leave most of each warp empty.</p>
<p>So choose a block size that is a multiple of 32, such as 64, 128 or 256. A few threads that wait at the end of the last block cost less than many empty warps.</p>
<p class="takeaway"><strong>Remember:</strong> make blocks a multiple of 32 threads, so that warps are full.</p>`,
  tryIt: 'Change line 14 to <code>double[2, 20](a, out)</code>. How many warp steps does line 8 take in that launch?',
  fix: {
    goal: 'This program adds 10 to 96 numbers, in 12 blocks of 8 threads. Output is right, but each warp is only a quarter full. Start the kernel with blocks of 32 threads, and just enough blocks for 96 numbers.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def more(a, out):
    i = cuda.grid(1)
    if i < a.size:
        out[i] = a[i] + 10

a = np.ones(96, np.float32)
a = cuda.to_device(a)
out = cuda.device_array_like(a)
more[12, 8](a, out)
print(out.copy_to_host().sum())
`, wanted: '1056.0',
    hints: ['Output should show 1056.0: 96 numbers, each 1 + 10. How many blocks of 32 threads hold 96 numbers?', 'The launch is <code>more[blocks, threads]</code>. With 32 threads in each block, 3 blocks hold 96.'],
    solution: [['more[12, 8](a, out)', 'more[3, 32](a, out)']],
    again: {find: /np\.ones\(96, np\.float32\)/, put: 'np.ones(96, np.float32) * 2', wanted: '1152.0', words: 'Output shows the wanted text, but not from the numbers in <code>a</code>. The page put 2 in every place, and Output was wrong.'},
    refuse(source) {
      const launch = /more\[\s*(\w+)\s*,\s*(\w+)\s*\]/.exec(source);
      if (!launch) return '';
      if (launch[2] !== '32') return 'Each block should have 32 threads, so that it fills one warp.';
      return Number(launch[1]) > 3 ? 'With 32 threads in a block, 3 blocks hold all 96 numbers. More blocks only add warps whose threads all wait.' : '';
    },
    pass: 'Three full warps now add 10 to the 96 numbers: 9 warp steps on line 8, where the 12 small blocks took 36.',
  },
  done: 'You can choose the size of a block so that warps are full.',
};
