// SPDX-License-Identifier: MIT
import {turned} from '../openings.mjs';
const rows = Array.from({length: 32}, (_, r) => r);
const map = {memory: [
  {name: 'm', rows: 32, pieces: 4, words: 'm: 32 rows, each of 4 pieces of 32 bytes'},
  {name: 'out', rows: 32, pieces: 4, words: 'out: 32 rows, each of 4 pieces of 32 bytes'},
], threads: 32};
const row0 = name => [0, 1, 2, 3].map(p => [name, 0, p]);
export default {
  id: 'turn-in-shared', title: 'Turn an array through shared memory',
  objective: 'Turn rows into columns with few requests, by going through shared memory.',
  topics: ['transpose'],
  intro: `<p>To turn an array, row <code>y</code> becomes column <code>y</code>. The kernel <code>turn</code> reads along a row, which is good. But then it stores down a column, with a stride.</p>
${turned}
<p>The kernel <code>turn_shared</code> first copies the numbers into shared memory, the small memory of its block. Requests are only for the GPU’s memory, where <code>m</code> and <code>out</code> are. Reading shared memory needs none.</p>
<p>Lines 15 and 16 are one call: they make a shared array of 32 rows of 32 numbers.</p>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def turn(m, out):
    x = cuda.threadIdx.x
    y = cuda.threadIdx.y
    v = m[y, x]
    out[x, y] = v

@cuda.jit
def turn_shared(m, out):
    x = cuda.threadIdx.x
    y = cuda.threadIdx.y
    t = cuda.shared.array(
        (32, 32), np.float32)
    t[y, x] = m[y, x]
    cuda.syncthreads()
    out[y, x] = t[x, y]

a = np.zeros((32, 32), np.float32)
a[0, 5] = 1
m = cuda.to_device(a)
out = cuda.device_array_like(m)
turn[1, (32, 32)](m, out)
r = out.copy_to_host()
turn_shared[1, (32, 32)](m, out)
s = out.copy_to_host()
print(r[5, 0], s[5, 0])
`, look: [[9, 9], [19, 19]],
  question: 'On line 9 the first warp stores with a stride: 32 requests. How many requests to the GPU’s memory does the first warp make on line 19?',
  choices: {A: '32', B: '4', C: '0'}, right: 'B',
  why: {
    A: '<strong>Not quite: it is B.</strong> On line 19 the warp reads <code>t[x, y]</code> with a stride, but <code>t</code> is in shared memory, which needs no requests. It stores in <code>out[y, x]</code>, along one row: 4 requests.',
    B: '<strong>Yes, B.</strong> The read of <code>t[x, y]</code> is from shared memory and needs no requests. The store in <code>out[y, x]</code> goes along one row of <code>out</code>, so 4 pieces hold it.',
    C: '<strong>Not quite: it is B.</strong> The read from <code>t</code> needs no requests, but the store in <code>out</code> goes to the GPU’s memory. It goes along one row, so it needs 4 requests.',
    '': '<strong>The answer is B.</strong> The read of <code>t[x, y]</code> is from shared memory and needs no requests. The store in <code>out[y, x]</code> goes along one row of <code>out</code>, so 4 pieces hold it.',
  },
  counts: {
    intro: 'The pictures show the first warp. The table adds up all 32 warps of the block, in each kernel.',
    cards: [
      {line: 9, say: 'Stored down a column: 32 requests.'},
      {line: 19, say: 'Turned in shared memory, then stored along a row: 4 requests.'},
    ],
    columns: ['requests'],
    shows: ['32 requests', '4 requests'],
  },
  mapIntro: 'Watch the first warp in the GPU’s memory. Shared memory is not in the picture, because it needs no requests.',
  map,
  places: [
    {from: 8, to: 8, work: true, pieces: row0('m'), say: 'The first warp reads row 0 of <code>m</code>, side by side: 4 requests.'},
    {from: 9, to: 9, work: true, pieces: rows.map(r => ['out', r, 0]), say: 'Thread <code>x</code> stores in <code>out[x, 0]</code>, in row <code>x</code>. The 32 values go to 32 rows: 32 requests.'},
    {from: 17, to: 17, work: true, pieces: row0('m'), say: 'In <code>turn_shared</code> the warp reads row 0 of <code>m</code> again, with 4 requests. It puts the values in row 0 of <code>t</code>, in shared memory.'},
    {from: 18, to: 18, work: false, say: 'All warps of the block wait here until every row of <code>t</code> is filled. Then a thread may read what another warp put there.'},
    {from: 19, to: 19, work: true, pieces: row0('out'), say: 'Thread <code>x</code> takes <code>t[x, 0]</code> from shared memory: no requests. It stores in <code>out[0, x]</code>, along row 0: 4 requests.'},
  ],
  after: `<h3>Where did the stride go?</h3>
<p>Both kernels give the same Output. The first warp of <code>turn</code> makes 4 + 32 requests. The first warp of <code>turn_shared</code> makes 4 + 4. The stride is still there, but in shared memory, where it needs no requests.</p>
<p>The barrier <code>cuda.syncthreads()</code> is needed, because a thread reads a value of <code>t</code> that another warp stored.</p>
<p>Turning rows into columns is called a <strong>transpose</strong>.</p>
<p class="takeaway"><strong>Remember:</strong> when a stride cannot be avoided, take it in shared memory.</p>`,
  tryIt: 'Change line 19 to <code>out[x, y] = t[y, x]</code>. Output stays the same. How many requests does line 19 make for each warp now?',
  fix: {
    goal: 'This kernel turns a picture of 32 × 32 pixels and makes it brighter by 1. It stores down a column on line 12, with a stride. Make it go through shared memory: read along a row of <code>p</code> into a shared array, wait, and store along a row of <code>out</code>.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def turned(p, out):
    x = cuda.threadIdx.x
    y = cuda.threadIdx.y
    v = p[y, x] + 1
    # Turn the values in
    # shared memory first,
    # then store a row.
    out[x, y] = v

a = np.zeros((32, 32), np.float32)
a[2, 7] = 5
p = cuda.to_device(a)
out = cuda.device_array_like(p)
turned[1, (32, 32)](p, out)
r = out.copy_to_host()
print(r[7, 2], r.sum())
`, wanted: '6.0 1029.0',
    hints: ['Output should show 6.0 1029.0. Follow the pixel <code>p[2, 7]</code>: in which place of <code>t</code> does it go, and in which place of <code>out</code> does it end?', 'Put <code>p[y, x] + 1</code> in <code>t[y, x]</code>. After the barrier, store <code>t[x, y]</code> in <code>out[y, x]</code>. Make the shared array with <code>t = cuda.shared.array((32, 32), np.float32)</code>.'],
    solution: [['    v = p[y, x] + 1\n    # Turn the values in\n    # shared memory first,\n    # then store a row.\n    out[x, y] = v', '    t = cuda.shared.array(\n        (32, 32), np.float32)\n    t[y, x] = p[y, x] + 1\n    cuda.syncthreads()\n    out[y, x] = t[x, y]']],
    again: {find: /a\[2, 7\] = 5/, put: 'a[3, 9] = 2', wanted: '1.0 1026.0', words: 'Output shows the wanted text, but not from the picture. The page put another pixel in the picture, and Output was wrong.'},
    refuse(source) {
      if (!/cuda\.shared\.array/.test(source)) return 'The kernel does not use shared memory yet. Turn the values in a shared array first.';
      if (!/cuda\.syncthreads\(\)/.test(source)) return 'A thread reads a value of the shared array that another warp stored. Let the block wait with <code>cuda.syncthreads()</code> before that.';
      if (/out\[\s*x\s*,/.test(source)) return 'The store in <code>out</code> still has <code>x</code> first, so it goes down a column. Store along a row: <code>out[y, x]</code>.';
      return '';
    },
    pass: 'Each warp now reads and stores along rows, with 4 requests each. The stride is in shared memory, where it needs no requests.',
  },
  done: 'You can turn an array through shared memory, with few requests.',
};
