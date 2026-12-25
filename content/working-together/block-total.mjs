// SPDX-License-Identifier: MIT
const map = {arrays: [{name: 'a', values: [1, 2, 3, 4]}, {name: 'out', values: [0, 0]}], threads: 4, blocks: 2, shared: {name: 's', values: ['?']}}, all = [0, 1, 2, 3];
export default {
  id: 'block-total', title: 'One total for each block',
  objective: 'Add up the numbers of each block in shared memory.',
  // No picture before the guess: the totals in the two shared memories would give the answer.
  intro: `<p>Often a program needs one total for each group of numbers, such as one for each day. Here each block adds up its own two numbers in <code>s</code>. This place is in shared memory, the small memory that the threads of one block share.</p>
<ul>
<li>Lines 9 and 10: one thread of each block sets the total to 0.</li>
<li>Line 12: each thread adds its number. No other thread can change the place in between.</li>
<li>Lines 14 and 15: one thread of each block stores the total. The number of its block is <code>b</code>.</li>
<li>Lines 11 and 13 are barriers: the block waits until all its threads are there.</li>
</ul>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def add(a, out):
    s = cuda.shared.array(1, np.int64)
    t = cuda.threadIdx.x
    b = cuda.blockIdx.x
    if t == 0:
        s[0] = 0
    cuda.syncthreads()
    cuda.atomic.add(s, 0, a[b * 2 + t])
    cuda.syncthreads()
    if t == 0:
        out[b] = s[0]

a = np.array([1, 2, 3, 4])
a = cuda.to_device(a)
zeros = np.zeros(2, np.int64)
out = cuda.to_device(zeros)
add[2, 2](a, out)
print(out.copy_to_host())
`, look: [[9, 15], [21, 21]],
  question: 'Two blocks add up 1, 2, 3 and 4. What will Output show?',
  choices: {A: '[3 10]', B: '[10 10]', C: '[3 7]'}, right: 'C',
  why: {
    A: '<strong>Not quite: it is C.</strong> Block 1 does not go on from the 3 of block 0. It has a total of its own, and thread 0 of each block sets this total to 0 first.',
    B: '<strong>Not quite: it is C.</strong> The blocks do not add to the same place. Each block has a total of its own in shared memory.',
    C: '<strong>Yes, C.</strong> Each block has a total of its own. Block 0 adds 1 and 2, and block 1 adds 3 and 4.',
    '': '<strong>The answer is C.</strong> Each block has a total of its own. Block 0 adds 1 and 2, and block 1 adds 3 and 4.',
  },
  mapIntro: 'Watch the two totals in shared memory.',
  map,
  places: [
    {from: 6, to: 6, shared: ['?', '?'], say: 'Each block gets one place in shared memory. The question mark means: nobody knows which number is there.'},
    {from: 9, to: 10, puts: [0, 2], hold: [0, '', 0, ''], shared: [0, 0], say: 'Thread 0 of each block sets the total to 0.'},
    {from: 11, to: 11, waits: all, shared: [0, 0], say: 'The other threads must not add before the 0 is there. So the whole block waits here.'},
    {from: 12, to: 12, hold: [1, 2, 3, 4], reads: all.map(i => [i, 'a', i]), puts: all, shared: [3, 7], say: 'Each thread reads its number and adds it to the total of its block, one thread after the other.'},
    {from: 13, to: 13, waits: all, shared: [3, 7], say: 'The total is ready only when all threads of the block have added. So the block waits once more.'},
    {from: 14, to: 15, hold: [3, '', 7, ''], shared: [3, 7], takes: [[0, 0], [2, 1]], stores: [[0, 'out', 0], [2, 'out', 1]], arrays: {out: [3, 7]}, say: 'Thread 0 of each block stores the total in the place of its block.'},
    {from: 22, to: 22, arrays: {out: [3, 7]}, say: 'The array <code>out</code> is copied back to the CPU’s memory. It has one total for each block.'},
  ],
  after: `<h3>Why set the total to 0?</h3>
<p>Shared memory is not empty at the start. It can still hold numbers from a block that ran there before.</p>
<p>The array <code>out</code> does not need this, because it was copied from an array of zeros.</p>
<p>So the program has two barriers, and each one has its reason. The first one stands between the 0 and the adding. The second one stands between the adding and the reading.</p>
<p class="takeaway"><strong>Remember:</strong> store a value in each place of shared memory before you read it or add to it.</p>`,
  tryIt: 'Change <code>s[0] = 0</code> to <code>s[0] = 100</code>. What are the two totals now?',
  fix: {
    goal: 'A machine writes a 1 for each good part and a 0 for each bad one. This program counts the good parts of two boxes, with one block for each box. Output should show [3 2], but the count of the second box is too large. Change one line.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def good(a, out):
    s = cuda.shared.array(1, np.int64)
    i = cuda.grid(1)
    t = cuda.threadIdx.x
    if i == 0:
        s[0] = 0
    cuda.syncthreads()
    cuda.atomic.add(s, 0, a[i])
    cuda.syncthreads()
    if t == 0:
        out[cuda.blockIdx.x] = s[0]

parts = [1, 1, 0, 1, 0, 1, 1, 0]
a = cuda.to_device(np.array(parts))
zeros = np.zeros(2, np.int64)
out = cuda.to_device(zeros)
good[2, 4](a, out)
print(out.copy_to_host())
`, wanted: '[3 2]',
    hints: ['The second box has 2 good parts. How many more than 2 does Output show, and where do they come from?', 'Each block has to set its own total to 0. Which threads run the line that does this, and to which block do they belong?'],
    solution: [['    if i == 0:', '    if t == 0:']],
    again: {find: /\[1, 1, 0, 1, 0, 1, 1, 0\]/, put: '[1, 0, 0, 0, 1, 1, 1, 1]', wanted: '[1 4]', words: 'Output shows the wanted counts, but the program is wrong for other boxes. Let each block count its own four parts.'},
    refuse(source) {
      return (source.replace(/#.*/g, '').match(/^    cuda\.syncthreads\(\)/gm) ?? []).length < 2 ? 'A barrier is missing. The simulated GPU can still give the right counts, but on a real GPU a thread may add before the 0 is there, or read before all have added.' : '';
    },
    pass: 'Thread 0 of each block sets the total of its own block to 0.',
  },
  done: 'You can work out one total for each block, and you know why it has to start at 0.',
};
