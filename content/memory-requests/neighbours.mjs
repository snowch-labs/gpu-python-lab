// SPDX-License-Identifier: MIT
import {rowAfterRow} from '../openings.mjs';
// The counts of step 2 come from the runtime (src/counts.mjs). The pictures there are drawn from them.
const rows = Array.from({length: 32}, (_, r) => r);
export default {
  id: 'neighbours', title: 'Neighbours or one row apart',
  objective: 'Find out how many requests to memory one warp makes when its threads read neighbours.',
  topics: ['coalesced reads', 'stride'],
  intro: `<p>A 2D array lies in memory row after row: <code>m[0, 0]</code>, <code>m[0, 1]</code> and so on to the end of row 0, then row 1. A warp does not fetch the value of each thread alone. It asks memory for <strong>pieces</strong> of 32 bytes. Each piece is one <strong>request</strong>. A number of type <code>np.float32</code> takes 4 bytes, so one piece holds 8 of them.</p>
${rowAfterRow}
<p>Here one warp of 32 threads copies one row of <code>m</code>. Then it copies one column.</p>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def by_row(m, out):
    i = cuda.grid(1)
    x = m[0, i]
    out[i] = x

@cuda.jit
def by_column(m, out):
    i = cuda.grid(1)
    x = m[i, 0]
    out[i] = x

a = np.ones((32, 32), np.float32)
m = cuda.to_device(a)
zeros = np.zeros(32, np.float32)
out = cuda.to_device(zeros)
by_row[1, 32](m, out)
by_column[1, 32](m, out)
print(out.copy_to_host().sum())
`, look: [[7, 7], [13, 13]],
  question: 'Lines 7 and 13 each read 32 numbers for one warp. How many requests to memory does each line make?',
  choices: {A: '4 and 4', B: '4 and 32', C: '32 and 32'}, right: 'B',
  why: {
    A: '<strong>Not quite: it is B.</strong> Line 7 reads 32 neighbours, 128 bytes in a row, so 4 pieces bring them all. Line 13 reads one number from each row. Those numbers lie 128 bytes apart, so each needs a piece of its own.',
    B: '<strong>Yes, B.</strong> Line 7 reads 32 neighbours, 128 bytes in a row, so 4 pieces bring them all. Line 13 reads one number from each of 32 rows, so each number needs a piece of its own.',
    C: '<strong>Not quite: it is B.</strong> The threads of a warp share their pieces. On line 7 they read 32 neighbours, 128 bytes in a row, and 4 pieces bring them all.',
    '': '<strong>The answer is B.</strong> Line 7 reads 32 neighbours, 128 bytes in a row, so 4 pieces bring them all. Line 13 reads one number from each of 32 rows, so each number needs a piece of its own.',
  },
  counts: {
    intro: 'One warp of 32 threads ran each kernel. Each orange box is one request for 32 bytes of memory.',
    cards: [
      {line: 7, say: 'Neighbours: 4 requests bring the 32 numbers.'},
      {line: 13, say: 'Each thread one row further: 32 requests, one for each thread.'},
    ],
    columns: ['requests'],
    shows: ['4 requests', '32 requests'],
  },
  mapIntro: 'Watch which pieces of memory the warp asks for on each line.',
  map: {memory: {name: 'm', rows: 32, pieces: 4}, threads: 32},
  places: [
    {from: 6, to: 6, work: true, count: 0, say: 'Each of the 32 threads gets its number <code>i</code>, from 0 to 31. This needs no memory.'},
    {from: 7, to: 7, work: true, pieces: [[0, 0], [0, 1], [0, 2], [0, 3]], say: 'Thread <code>i</code> reads <code>m[0, i]</code>. The 32 numbers stand side by side in row 0, so the 4 pieces of that row hold them all. That is 4 requests.'},
    {from: 8, to: 8, work: true, count: 4, say: 'The threads store in <code>out</code>, another array. Its 32 places are neighbours too, so 4 requests take the values there.'},
    {from: 13, to: 13, work: true, pieces: rows.map(r => [r, 0]), say: 'Thread <code>i</code> reads <code>m[i, 0]</code>, the first number of row <code>i</code>. The 32 numbers lie one row apart. A piece holds only 8 neighbours, so each number needs a piece of its own: 32 requests.'},
    {from: 14, to: 14, work: true, count: 4, say: 'The store in <code>out</code> takes 4 requests again, because thread <code>i</code> stores in place <code>i</code>.'},
  ],
  after: `<p>The same 32 numbers cost 4 requests or 32. When the threads of a warp read neighbours, they share the pieces. When each thread reads one row further, the distance is called a <strong>stride</strong>, and each thread needs a piece of its own.</p>
<p>Each request takes time on a real GPU too, so programs try to let neighbouring threads read neighbouring values. Step 2 shows counts in this model GPU, not times.</p>
<p>When neighbouring threads share requests, their reads are called <strong>coalesced reads</strong>.</p>
<p class="takeaway"><strong>Remember:</strong> threads that read neighbours share their requests to memory.</p>`,
  tryIt: 'Change line 13 to <code>x = m[0, i]</code> too. Run it, and look at the requests of line 13.',
  fix: {
    goal: 'Each of 32 shops stores its sales of 8 days. The kernel adds up the 8 days of each shop, and Output is right. But the array has one row for each shop, so on line 9 the threads read with a stride. Change the array so that it has one row for each day: 8 rows of 32 numbers. Then let thread <code>i</code> read row <code>d</code>.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def totals(sales, out):
    i = cuda.grid(1)
    s = 0.0
    for d in range(8):
        s += sales[i, d]
    out[i] = s

a = np.full((32, 8), 2, np.float32)
sales = cuda.to_device(a)
zeros = np.zeros(32, np.float32)
out = cuda.to_device(zeros)
totals[1, 32](sales, out)
print(out.copy_to_host().sum())
`, wanted: '512.0',
    hints: ['In the array with one row for each day, where is the number of shop <code>i</code> on day <code>d</code>? Which number comes first in the brackets?', 'Two lines change: line 9, which reads, and line 12, which makes the array. Its shape is (rows, columns).'],
    solution: [['        s += sales[i, d]', '        s += sales[d, i]'], ['a = np.full((32, 8), 2, np.float32)', 'a = np.full((8, 32), 2, np.float32)']],
    again: {find: /np\.full\(\((\d+), (\d+)\), 2,/, put: (all, r, c) => `np.full((${r}, ${c}), 3,`, wanted: '768.0', words: 'Output shows the wanted text, but not from the sales. The page put 3 in every place of the array, and Output was wrong.'},
    refuse(source) {
      if (/sales\[\s*i\s*,/.test(source)) return 'Thread <code>i</code> still reads row <code>i</code>, so the threads of the warp read with a stride. Let it read row <code>d</code>.';
      if (/np\.full\(\(\s*32\s*,\s*8\s*\)/.test(source)) return 'The array still has one row for each shop. Give it one row for each day.';
      return '';
    },
    pass: 'In each step of the loop the 32 threads now read 32 neighbours in row <code>d</code>, so 4 requests bring them in place of 32.',
  },
  done: 'You know why threads of one warp should read neighbouring values.',
};
