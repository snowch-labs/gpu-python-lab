// SPDX-License-Identifier: MIT
import {blockOfRows} from '../openings.mjs';
const rows = Array.from({length: 32}, (_, r) => r);
export default {
  id: 'along-the-row', title: 'Which way x goes',
  objective: 'Find out which threads of a block make one warp, and let them read along a row.',
  topics: ['row-major order'],
  intro: `<p>A block can have two numbers for its size. With <code>[1, (32, 32)]</code> one block has 32 × 32 threads. Each thread gets two numbers: <code>cuda.threadIdx.x</code> and <code>cuda.threadIdx.y</code>, each from 0 to 31.</p>
<p>The GPU numbers the threads of a block <code>x</code> first, then <code>y</code>, and each 32 in turn make one warp. This block is 32 wide, so the first warp holds the threads with <code>y</code> = 0 and <code>x</code> from 0 to 31.</p>
${blockOfRows}
<p>Both kernels copy the same 32 × 32 numbers. They only use <code>x</code> and <code>y</code> the other way round.</p>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def along(m, out):
    x = cuda.threadIdx.x
    y = cuda.threadIdx.y
    v = m[y, x]
    out[y, x] = v

@cuda.jit
def across(m, out):
    x = cuda.threadIdx.x
    y = cuda.threadIdx.y
    v = m[x, y]
    out[x, y] = v

a = np.ones((32, 32), np.float32)
m = cuda.to_device(a)
out = cuda.device_array_like(m)
along[1, (32, 32)](m, out)
across[1, (32, 32)](m, out)
print(out.copy_to_host().sum())
`, look: [[8, 8], [15, 15]],
  question: 'Look at the first warp: y is 0, and x goes from 0 to 31. How many requests does that warp make on line 8, and on line 15?',
  choices: {A: '4 and 4', B: '32 and 4', C: '4 and 32'}, right: 'C',
  why: {
    A: '<strong>Not quite: it is C.</strong> On line 15 the threads of the warp read <code>m[x, y]</code>, so each one reads in another row. Each number needs a piece of its own.',
    B: '<strong>Not quite: it is C.</strong> The first number in the brackets is the row. On line 8 the row is <code>y</code>, the same for the whole warp, so its threads read neighbours in one row.',
    C: '<strong>Yes, C.</strong> On line 8 the whole warp reads row <code>y</code>, so 4 pieces hold its 32 neighbours. On line 15 each thread reads in row <code>x</code>, its own row, so the warp needs 32 pieces.',
    '': '<strong>The answer is C.</strong> On line 8 the whole warp reads row <code>y</code>, so 4 pieces hold its 32 neighbours. On line 15 each thread reads in row <code>x</code>, its own row, so the warp needs 32 pieces.',
  },
  counts: {
    intro: 'The pictures show the first warp of each kernel. The table adds up all 32 warps of the block.',
    cards: [
      {line: 8, say: '<code>m[y, x]</code>: the warp reads along one row. 4 requests.'},
      {line: 15, say: '<code>m[x, y]</code>: each thread reads in its own row. 32 requests.'},
    ],
    columns: ['requests'],
    shows: ['4 requests', '32 requests'],
  },
  mapIntro: 'Watch the first warp, with y = 0, on each line.',
  map: {memory: {name: 'm', rows: 32, pieces: 4}, threads: 32},
  places: [
    {from: 6, to: 7, work: true, count: 0, say: 'The threads of the first warp get <code>x</code> from 0 to 31, and all of them get <code>y</code> = 0.'},
    {from: 8, to: 8, work: true, pieces: [[0, 0], [0, 1], [0, 2], [0, 3]], say: 'Thread <code>x</code> reads <code>m[0, x]</code>. All 32 threads read in row 0, side by side: 4 requests.'},
    {from: 9, to: 9, work: true, count: 4, say: 'They store side by side in row 0 of <code>out</code>: 4 requests.'},
    {from: 15, to: 15, work: true, pieces: rows.map(r => [r, 0]), say: 'Thread <code>x</code> reads <code>m[x, 0]</code>, the first number of row <code>x</code>. The 32 threads read in 32 rows: 32 requests.'},
    {from: 16, to: 16, work: true, count: 32, say: 'The store goes to 32 rows of <code>out</code> too: 32 requests. The other 31 warps do the same, each in its own column.'},
  ],
  after: `<h3>Why does <code>x</code> belong in the second place?</h3>
<p>In a 2D array the first number in the brackets is the row, and the second is the place in the row. The threads of a warp have neighbouring <code>x</code>. So <code>x</code> belongs in the second place: <code>m[y, x]</code>.</p>
<p>Both kernels give the same Output. Only the requests to memory differ, and step 2 shows what the simulated GPU counted.</p>
<p>NumPy stores the rows of an array one after the other. This is called <strong>row-major order</strong>.</p>
<p class="takeaway"><strong>Remember:</strong> let <code>x</code> go along the row, as in <code>m[y, x]</code>.</p>`,
  tryIt: 'In <code>across</code>, change only line 16 to <code>out[y, x] = v</code>. Now the kernel turns the array: row <code>x</code> becomes column <code>x</code>. Which of its two lines still makes 32 requests for each warp?',
  fix: {
    goal: 'This kernel makes a picture of 32 × 32 pixels brighter by 10. Output is right, but on line 8 each thread of a warp reads in its own row. Let the warps read and store along the rows.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def brighter(p, out):
    x = cuda.threadIdx.x
    y = cuda.threadIdx.y
    out[x, y] = p[x, y] + 10

a = np.ones((32, 32), np.float32)
p = cuda.to_device(a)
out = cuda.device_array_like(p)
brighter[1, (32, 32)](p, out)
print(out.copy_to_host().sum())
`, wanted: '11264.0',
    hints: ['Output should show 11264.0: 1024 pixels, each 1 + 10. Does line 8 still add 10, and does it store in the same place that it reads?', 'Line 8 should read <code>p[y, x]</code>, add 10, and store the result in <code>out[y, x]</code>.'],
    solution: [['    out[x, y] = p[x, y] + 10', '    out[y, x] = p[y, x] + 10']],
    again: {find: /np\.ones\(\(32, 32\), np\.float32\)/, put: 'np.ones((32, 32), np.float32) * 3', wanted: '13312.0', words: 'Output shows the wanted text, but not from the picture. The page put 3 in every pixel, and Output was wrong.'},
    refuse(source) {
      return /\[\s*x\s*,\s*y\s*\]/.test(source) ? 'A line still has <code>[x, y]</code>, so each thread of a warp uses its own row there. Write <code>[y, x]</code>.' : '';
    },
    pass: 'The 32 threads of each warp now read 32 neighbours in one row, and store them side by side: 4 requests each in place of 32.',
  },
  done: 'You know which threads make a warp, and how to let them read along a row.',
};
