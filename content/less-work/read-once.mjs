// SPDX-License-Identifier: MIT
import {threeEach} from '../openings.mjs';
const map = {memory: {name: 'a', rows: 1, pieces: 8, words: 'a: 64 numbers of 4 bytes,\nin 8 pieces of 32 bytes'}, threads: 32};
const first = count => Array.from({length: count}, (_, p) => [0, p]);
export default {
  id: 'read-once', title: 'Read a value once',
  objective: 'Find out what it costs when neighbouring threads read the same values, and read each value only once.',
  intro: `<p>To smooth a row of numbers, each thread takes the mean of its number and its two neighbours. So each number of <code>a</code> is read by three threads.</p>
${threeEach}
<p>The kernel <code>smooth</code> reads all three from <code>a</code>. The kernel <code>smooth_shared</code> first copies <code>a</code> into shared memory, one number for each thread, and then reads the neighbours there. Shared memory needs no requests.</p>
<p>Both kernels run with one block of 64 threads, which is 2 warps.</p>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def smooth(a, out):
    i = cuda.grid(1)
    if 0 < i < 63:
        v = a[i-1] + a[i] + a[i+1]
        out[i] = v / 3

@cuda.jit
def smooth_shared(a, out):
    i = cuda.grid(1)
    t = cuda.threadIdx.x
    s = cuda.shared.array(
        65, np.float32)
    s[t + 1] = a[i]
    cuda.syncthreads()
    if 0 < i < 63:
        v = s[t] + s[t+1] + s[t+2]
        out[i] = v / 3

a = np.ones(64, np.float32)
a = cuda.to_device(a)
out = np.zeros(64, np.float32)
out = cuda.to_device(out)
smooth[1, 64](a, out)
smooth_shared[1, 64](a, out)
print(out.copy_to_host().sum())
`, look: [[8, 8], [17, 17]],
  question: 'Line 8 reads three numbers of <code>a</code> for each thread. Line 17 reads one. How do the requests of line 8 compare with those of line 17?',
  choices: {A: 'about the same', B: 'about 3 times as many', C: 'about half'}, right: 'B',
  why: {
    A: '<strong>Not quite: it is B.</strong> The three numbers of a thread are neighbours, but each of the three reads makes requests of its own for the whole warp. So line 8 asks for its pieces three times.',
    B: '<strong>Yes, B.</strong> Each of the three reads on line 8 makes requests of its own for the whole warp, so the warp asks for almost the same pieces three times. Line 17 asks for them once.',
    C: '<strong>Not quite: it is B.</strong> Line 17 reads each number once. Line 8 reads three numbers for each thread, and each of the three reads asks memory again.',
    '': '<strong>The answer is B.</strong> Each of the three reads on line 8 makes requests of its own for the whole warp, so the warp asks for almost the same pieces three times. Line 17 asks for them once.',
  },
  counts: {
    intro: 'The pictures show the first warp. The table adds up both warps.',
    cards: [
      {line: 8, say: 'Three reads from <code>a</code>: the warp asks for the same pieces again.'},
      {line: 17, say: 'One read from <code>a</code>. The neighbours come from shared memory.'},
    ],
    columns: ['requests'],
    shows: ['13 requests', '4 requests'],
  },
  mapIntro: 'Watch the first warp, with threads 0 to 31.',
  map,
  places: [
    {from: 7, to: 7, work: true, count: 0, say: 'Thread 0 has no left neighbour, so it skips the next lines. Threads 1 to 31 go on.'},
    {from: 8, to: 8, work: true, pieces: first(5), count: 13, say: 'The warp reads <code>a[i-1]</code>, then <code>a[i]</code>, then <code>a[i+1]</code>. Each read asks for the pieces that it needs: 4, 4 and 5. That is 13 requests for numbers in only 5 pieces.'},
    {from: 9, to: 9, work: true, count: 4, say: 'The threads store their means side by side in <code>out</code>: 4 requests.'},
    {from: 17, to: 17, work: true, pieces: first(4), say: 'In <code>smooth_shared</code> each thread reads one number of <code>a</code>, its own: 4 requests. It puts the number in shared memory, one place further on.'},
    {from: 18, to: 18, work: false, say: 'The block waits until every number is in shared memory, because a thread reads the numbers of its neighbours.'},
    {from: 20, to: 20, work: true, count: 0, say: 'Each thread reads three numbers from shared memory. This needs no requests.'},
  ],
  after: `<h3>Why does line 8 ask for the same pieces again?</h3>
<p>When neighbouring threads need the same values, each read from the GPU’s memory asks again. Read each value once into shared memory, and let the threads take their neighbours from there.</p>
<p>Shared memory is small: each block usually has some tens of thousands of bytes, about ten thousand numbers of 4 bytes. So this works for values that the threads of one block share.</p>
<p class="takeaway"><strong>Remember:</strong> a value that several threads need is best read once into shared memory.</p>`,
  tryIt: 'In <code>smooth</code>, take out <code>a[i-1] + </code> on line 8. How many requests does line 8 make for both warps now?',
  fix: {
    goal: 'This kernel finds how much a row of numbers changes: thread <code>i</code> takes its right neighbour minus its left neighbour. Output is right, but line 13 reads two numbers of <code>a</code> for each thread. Copy <code>a</code> into shared memory first, wait, and read both neighbours there.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def change(a, out):
    i = cuda.grid(1)
    # Copy a into a shared
    # array here: thread t
    # puts a[i] in place
    # t + 1. Then let the
    # block wait.
    if 0 < i < 63:
        d = a[i+1] - a[i-1]
        out[i] = d

a = np.zeros(64, np.float32)
a[10] = 4
a = cuda.to_device(a)
out = np.zeros(64, np.float32)
out = cuda.to_device(out)
change[1, 64](a, out)
r = out.copy_to_host()
print(r[9], r[11], r.sum())
`, wanted: '4.0 -4.0 0.0',
    hints: ['Output should show 4.0 -4.0 0.0. Which place of the shared array holds <code>a[i+1]</code>, when thread <code>t</code> puts <code>a[i]</code> in place <code>t + 1</code>?', 'Set <code>t = cuda.threadIdx.x</code>, make the shared array with <code>s = cuda.shared.array(65, np.float32)</code>, and put <code>a[i]</code> in <code>s[t + 1]</code>. After <code>cuda.syncthreads()</code>, the right neighbour is <code>s[t+2]</code> and the left one is <code>s[t]</code>.'],
    solution: [['    i = cuda.grid(1)\n    # Copy a into a shared\n    # array here: thread t\n    # puts a[i] in place\n    # t + 1. Then let the\n    # block wait.\n    if 0 < i < 63:\n        d = a[i+1] - a[i-1]', '    i = cuda.grid(1)\n    t = cuda.threadIdx.x\n    s = cuda.shared.array(\n        65, np.float32)\n    s[t + 1] = a[i]\n    cuda.syncthreads()\n    if 0 < i < 63:\n        d = s[t+2] - s[t]']],
    again: {find: /a\[10\] = 4/, put: 'a[10] = 2', wanted: '2.0 -2.0 0.0', words: 'Output shows the wanted text, but not from the numbers in <code>a</code>. The page put another number there, and Output was wrong.'},
    refuse(source) {
      if (!/cuda\.shared\.array/.test(source)) return 'The kernel has no shared array yet. Make one with <code>cuda.shared.array</code>, and copy <code>a</code> into it first.';
      if (!/cuda\.syncthreads\(\)/.test(source)) return 'A thread reads numbers that its neighbours put in shared memory. Let the block wait with <code>cuda.syncthreads()</code> before that.';
      if (/a\[\s*i\s*[+-]/.test(source)) return 'A line still reads a neighbour from <code>a</code>. Read the neighbours from the shared array.';
      return '';
    },
    pass: 'Each thread now reads one number of <code>a</code>, and takes both neighbours from shared memory.',
  },
  done: 'You know how to read a value once when several threads need it.',
};
