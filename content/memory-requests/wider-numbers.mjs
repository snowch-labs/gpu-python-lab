// SPDX-License-Identifier: MIT
import {fourAndEight} from '../openings.mjs';
const map = {memory: [
  {name: 'a', rows: 1, pieces: 4, words: 'a: 32 numbers of 4 bytes,\nin pieces of 32 bytes'},
  {name: 'b', rows: 1, pieces: 8, words: 'b: 32 numbers of 8 bytes,\nin pieces of 32 bytes'},
], threads: 32};
const all = (name, count) => Array.from({length: count}, (_, p) => [name, 0, p]);
export default {
  id: 'wider-numbers', title: 'Wider numbers, more pieces',
  objective: 'Find out how the size of each number changes the requests of a warp.',
  intro: `<p>A warp asks memory for pieces of 32 bytes. A number of type <code>np.float32</code> takes 4 bytes. A number of type <code>np.float64</code> takes 8 bytes: it is more exact, and it is twice as wide.</p>
${fourAndEight}
<p>Here two kernels do the same work. Each thread copies one number. The kernel <code>four_bytes</code> copies numbers of 4 bytes, and <code>eight_bytes</code> copies numbers of 8 bytes. In both, neighbouring threads read neighbours.</p>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def four_bytes(a, out):
    i = cuda.grid(1)
    x = a[i]
    out[i] = x

@cuda.jit
def eight_bytes(b, out):
    i = cuda.grid(1)
    x = b[i]
    out[i] = x

a = np.ones(32, np.float32)
b = np.ones(32, np.float64)
a = cuda.to_device(a)
b = cuda.to_device(b)
out_a = cuda.device_array_like(a)
out_b = cuda.device_array_like(b)
four_bytes[1, 32](a, out_a)
eight_bytes[1, 32](b, out_b)
print(out_b.copy_to_host().sum())
`, look: [[7, 7], [13, 13]],
  question: 'Line 7 reads 32 numbers of 4 bytes, and line 13 reads 32 numbers of 8 bytes. How many requests does each line make?',
  choices: {A: '4 and 4', B: '4 and 8', C: '4 and 32'}, right: 'B',
  why: {
    A: '<strong>Not quite: it is B.</strong> On line 13 the 32 numbers take 256 bytes. A piece holds 32 bytes, so 8 pieces are needed.',
    B: '<strong>Yes, B.</strong> 32 numbers of 4 bytes take 128 bytes: 4 pieces. 32 numbers of 8 bytes take 256 bytes: 8 pieces.',
    C: '<strong>Not quite: it is B.</strong> The threads still read neighbours, so they share pieces. A piece of 32 bytes holds 4 numbers of 8 bytes, so the 32 numbers need 8 pieces.',
    '': '<strong>The answer is B.</strong> 32 numbers of 4 bytes take 128 bytes: 4 pieces. 32 numbers of 8 bytes take 256 bytes: 8 pieces.',
  },
  counts: {
    intro: 'One warp of 32 threads ran each kernel. Each orange box is one request for 32 bytes of memory.',
    cards: [
      {line: 7, say: 'Numbers of 4 bytes: 4 requests.'},
      {line: 13, say: 'Numbers of 8 bytes: 8 requests, twice as many.'},
    ],
    columns: ['requests'],
    shows: ['4 requests', '8 requests'],
  },
  mapIntro: 'Watch how many pieces the warp needs for each kind of number.',
  map,
  places: [
    {from: 7, to: 7, work: true, pieces: all('a', 4), say: 'The 32 numbers of <code>a</code> take 32 × 4 = 128 bytes, side by side. The 4 pieces of 32 bytes hold them all: 4 requests.'},
    {from: 8, to: 8, work: true, count: 4, say: 'The threads store 32 numbers of 4 bytes in <code>out_a</code>. That is 4 requests again.'},
    {from: 13, to: 13, work: true, pieces: all('b', 8), say: 'The 32 numbers of <code>b</code> take 32 × 8 = 256 bytes. One piece holds only 4 of them, so the warp needs 8 pieces: 8 requests.'},
    {from: 14, to: 14, work: true, count: 8, say: 'The store in <code>out_b</code> takes 8 requests too.'},
  ],
  after: `<h3>Why do wider numbers need more requests?</h3>
<p>The number of requests follows the bytes that a warp reads, not the number of threads. Numbers of 8 bytes need twice the requests of numbers of 4 bytes.</p>
<p>So use <code>np.float64</code> only where a program needs its exactness. Many GPU programs keep their numbers in <code>np.float32</code>.</p>
<p class="takeaway"><strong>Remember:</strong> wider numbers need more requests for the same number of threads.</p>`,
  tryIt: 'Change line 17 to <code>np.int8</code>, a number of 1 byte. How many requests does line 13 make now?',
  fix: {
    goal: 'This kernel scales 32 readings by 2. It reads and stores numbers of type <code>np.float64</code>, but the readings have only whole numbers up to 100, so <code>np.float32</code> is exact enough. Make both arrays hold numbers of 4 bytes, so that each line asks for 4 pieces in place of 8.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def scale(r, out):
    i = cuda.grid(1)
    out[i] = r[i] * 2

a = np.full(32, 50, np.float64)
r = cuda.to_device(a)
out = cuda.device_array_like(r)
scale[1, 32](r, out)
print(out.copy_to_host().sum())
`, wanted: '3200.0',
    hints: ['Which line says how many bytes each number takes? The array <code>out</code> is made like <code>r</code>.', 'The type is the last thing in the brackets on line 9.'],
    solution: [['a = np.full(32, 50, np.float64)', 'a = np.full(32, 50, np.float32)']],
    again: {find: /np\.full\(32, 50,/, put: 'np.full(32, 25,', wanted: '1600.0', words: 'Output shows the wanted text, but not from the readings. The page put 25 in every place of the array, and Output was wrong.'},
    refuse(source) {
      return /float64/.test(source) ? 'The program still has numbers of 8 bytes. Make every number take 4 bytes.' : '';
    },
    pass: 'The 32 numbers of 4 bytes now fit into 4 pieces on each line, in place of 8.',
  },
  done: 'You know how the size of a number changes the requests to memory.',
};
