// SPDX-License-Identifier: MIT
import {barrierFault, sharedName} from '../barriers.mjs';
import {threadsPicture} from '../threads.mjs';

const both = {arrays: [{name: 'a', values: [10, 20, 30, 40]}, {name: 'out', values: [0, 0, 0, 0]}], threads: 4, blocks: 2, shared: {name: 's', values: ['', '']}};
const one = {arrays: [{name: 'a', values: [10, 20, 30, 40]}, {name: 'out', values: [0, 0, 0, 0]}], threads: 2, group: 'one block', shared: {name: 's', values: ['', '']}}, all = [0, 1, 2, 3];
export default {
  id: 'block-memory', title: 'A small and fast memory',
  objective: 'Let the threads of a block swap numbers in shared memory.',
  topics: ['shared memory'],
  intro: `<p>The GPU’s memory is the large memory outside the SMs, far away from the cores. So each SM also has a small and fast memory of its own, inside the SM. It is called <strong>shared memory</strong>, because the threads of a block share it.</p>
<figure class="intro-picture">${threadsPicture(one, {}, 'The GPU’s memory above holds the arrays a and out. Below it is an SM with threads 0 and 1 of one block, and with a small shared memory called s, which has two places.')}
<figcaption>One block with its two threads. The array <code>s</code> is in shared memory. The program starts two such blocks.</figcaption></figure>
<ul>
<li>Lines 6 and 7 make the array <code>s</code> in shared memory. It has two places.</li>
<li>Line 9: <code>t</code> is the number of the thread inside its own block, 0 or 1.</li>
<li>Line 11 is a barrier: each thread waits there until its whole block has stored a number.</li>
</ul>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def swap(a, out):
    s = cuda.shared.array(
        2, np.int64)
    i = cuda.grid(1)
    t = cuda.threadIdx.x
    s[t] = a[i]
    cuda.syncthreads()
    out[i] = s[1 - t]

a = np.array([10, 20, 30, 40])
a = cuda.to_device(a)
zeros = np.zeros(4, np.int64)
out = cuda.to_device(zeros)
swap[2, 2](a, out)
print(out.copy_to_host())
`, look: [[6, 12], [18, 18]],
  question: 'Line 18 starts two blocks with two threads each. What will Output show?',
  choices: {A: '[20 10 40 30]', B: '[40 30 40 30]', C: '[20 10 20 10]'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> Each block has a shared memory of its own. So the two threads of each block swap their two numbers, and the blocks do not mix.',
    B: '<strong>Not quite: it is A.</strong> Block 1 does not write over the numbers of block 0. Each block has a shared memory of its own.',
    C: '<strong>Not quite: it is A.</strong> Block 1 does not find the numbers of block 0. Its own threads stored 30 and 40 before they read.',
    '': '<strong>The answer is A.</strong> Each block has a shared memory of its own. So the two threads of each block swap their two numbers, and the blocks do not mix.',
  },
  mapIntro: 'Follow the four numbers through the two shared memories.',
  map: both,
  places: [
    {from: 6, to: 7, say: 'Each block gets its own <code>s</code> with two places. Nothing is stored there yet.'},
    {from: 8, to: 9, numbers: [0, 1, 0, 1], say: 'The number <code>i</code> goes on from block to block: 0, 1, 2, 3. The number <code>t</code> starts again in each block. The circles show <code>t</code>.'},
    {from: 10, to: 10, hold: [10, 20, 30, 40], reads: all.map(i => [i, 'a', i]), puts: all, shared: [10, 20, 30, 40], say: 'Each thread reads its number from <code>a</code>, and stores it in the shared memory of its own block.'},
    {from: 11, to: 11, shared: [10, 20, 30, 40], waits: all, say: 'The threads wait until their whole block has stored. Block 0 and block 1 do not wait for each other.'},
    {from: 12, to: 12, hold: [20, 10, 40, 30], shared: [10, 20, 30, 40], takes: [[0, 1], [1, 0], [2, 3], [3, 2]], stores: all.map(i => [i, 'out', i]), arrays: {out: [20, 10, 40, 30]}, say: 'Each thread takes the number of the other thread in its block. It stores this number in its own place of <code>out</code>, in the GPU’s memory.'},
    {from: 19, to: 19, arrays: {out: [20, 10, 40, 30]}, say: 'The array <code>out</code> is copied back to the CPU’s memory. Only what a thread stored in the GPU’s memory can be copied back.'},
  ],
  after: `<h3>When does shared memory help?</h3>
<p>Threads use it for numbers that only their own block needs, and only for a short time. The way to it is shorter than the way to the GPU’s memory. When an SM holds several blocks, each block gets a part of its own.</p>
<p>It is small: a block usually has some tens of thousands of bytes, about ten thousand numbers of 4 bytes. When the block has ended, your program cannot read it any more. So store the results in the GPU’s memory.</p>
<p class="takeaway"><strong>Remember:</strong> each block has its own shared memory. Use <code>cuda.threadIdx.x</code> for a place in it, because this number starts at 0 in every block.</p>`,
  tryIt: 'Change <code>1 - t</code> to <code>t</code>. What does each thread find in shared memory now?',
  fix: {
    goal: 'This program should turn the four numbers of each block around, so that Output shows [4 3 2 1 8 7 6 5]. Instead the last four places hold 0. Change one line.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def turn(a, out):
    s = cuda.shared.array(
        4, np.int64)
    i = cuda.grid(1)
    t = cuda.threadIdx.x
    s[t] = a[i]
    cuda.syncthreads()
    out[t] = s[3 - t]

row = [1, 2, 3, 4, 5, 6, 7, 8]
a = cuda.to_device(np.array(row))
zeros = np.zeros(8, np.int64)
out = cuda.to_device(zeros)
turn[2, 4](a, out)
print(out.copy_to_host())
`, wanted: '[4 3 2 1 8 7 6 5]',
    hints: ['Block 1 has worked too, but its four numbers are not in the last four places. Where did its threads store them?', 'The array <code>out</code> is in the GPU’s memory, and both blocks use it. Which of the two numbers of a thread goes on from block to block?'],
    solution: [['    out[t] = s[3 - t]', '    out[i] = s[3 - t]']],
    again: {find: /\[1, 2, 3, 4, 5, 6, 7, 8\]/, put: '[9, 7, 5, 3, 2, 4, 6, 1]', wanted: '[3 5 7 9 1 6 4 2]', words: 'Output shows the wanted numbers, but the kernel did not turn them around. The page put other numbers in <code>row</code>, and Output was wrong.'},
    refuse(source) {
      return barrierFault(source, sharedName(source)) ? 'The barrier does not stand between the line that stores in shared memory and the line that reads there. The simulated GPU can still give the right numbers, but on a real GPU a thread may read a place before another thread has stored there.' : '';
    },
    pass: 'In shared memory each thread uses its number inside the block, and in the GPU’s memory its number among all threads.',
  },
  done: 'You can give each block a small memory of its own, and choose the right number for a place in it.',
};
