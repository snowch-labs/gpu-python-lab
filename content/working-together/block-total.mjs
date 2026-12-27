// SPDX-License-Identifier: MIT
import {threadsPicture} from '../threads.mjs';
import {barrierFault, sharedName} from '../barriers.mjs';
const map = {arrays: [{name: 'a', values: [1, 2, 3, 4]}, {name: 'out', values: [0, 0]}], threads: 4, blocks: 2, shared: {name: 's', values: ['?']}}, all = [0, 1, 2, 3];
export default {
  id: 'block-total', title: 'One total for each block',
  objective: 'Add up the numbers of each block in shared memory.',
  topics: ['reduction'],
  // The picture leaves the two totals open, because they are the question.
  intro: `<p>Often a program needs one total for each group of numbers, such as one for each day. In this program the threads add their numbers to <code>s</code>. This place is in shared memory, the small memory that the threads of one block share. An SM, short for streaming multiprocessor, is a group of cores that runs a block.</p>
<ul>
<li>Lines 10 and 11: one thread of each block sets the total to 0.</li>
<li>Line 13: each thread adds its number. No other thread can change the place in between.</li>
<li>Lines 15 and 16: one thread of each block stores the total. The call <code>cuda.blockIdx.x</code> gives the number of the block.</li>
<li>Lines 12 and 14 are barriers: the block waits until all its threads are there.</li>
</ul>
<figure class="intro-picture">${threadsPicture(map, {}, 'The GPU’s memory holds the array a with 1, 2, 3 and 4, and the array out with two places. Below it are two SMs. Each runs one block with two threads, and has a place called s in its shared memory.')}
<figcaption>Two blocks with two threads each. The totals are not known yet.</figcaption></figure>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def add(a, out):
    s = cuda.shared.array(
        1, np.int64)
    i = cuda.grid(1)
    t = cuda.threadIdx.x
    if t == 0:
        s[0] = 0
    cuda.syncthreads()
    cuda.atomic.add(s, 0, a[i])
    cuda.syncthreads()
    if t == 0:
        out[cuda.blockIdx.x] = s[0]

a = np.array([1, 2, 3, 4])
a = cuda.to_device(a)
zeros = np.zeros(2, np.int64)
out = cuda.to_device(zeros)
add[2, 2](a, out)
print(out.copy_to_host())
`, look: [[10, 16], [22, 22]],
  question: 'Two blocks add up 1, 2, 3 and 4. What will Output show?',
  choices: {A: '[3 10]', B: '[10 10]', C: '[3 7]'}, right: 'C',
  why: {
    A: '<strong>Not quite: it is C.</strong> Block 1 does not go on from the 3 of block 0. It has a total of its own, and the first thread of each block sets this total to 0 first.',
    B: '<strong>Not quite: it is C.</strong> The blocks do not add to the same place. Each block has a total of its own in shared memory.',
    C: '<strong>Yes, C.</strong> Each block has a total of its own. Block 0 adds 1 and 2, and block 1 adds 3 and 4.',
    '': '<strong>The answer is C.</strong> Each block has a total of its own. Block 0 adds 1 and 2, and block 1 adds 3 and 4.',
  },
  mapIntro: 'Watch the two totals in shared memory. SM is short for streaming multiprocessor, the group of cores that runs a block.',
  map,
  places: [
    {from: 6, to: 7, shared: ['?', '?'], say: 'Each block gets one place in shared memory. The question mark means: nobody knows which number is there.'},
    {from: 10, to: 11, puts: [0, 2], hold: [0, '', 0, ''], shared: [0, 0], say: 'The first thread of each block sets the total to 0.'},
    {from: 12, to: 12, waits: all, shared: [0, 0], say: 'The other threads must not add before the 0 is there. So the whole block waits here.'},
    {from: 13, to: 13, hold: [1, 2, 3, 4], reads: all.map(i => [i, 'a', i]), puts: all, shared: [3, 7], say: 'Each thread reads its number and adds it to the total of its block, one thread after the other.'},
    {from: 14, to: 14, waits: all, shared: [3, 7], say: 'The total is ready only when all threads of the block have added. So the block waits once more.'},
    {from: 15, to: 16, hold: [3, '', 7, ''], shared: [3, 7], takes: [[0, 0], [2, 1]], stores: [[0, 'out', 0], [2, 'out', 1]], arrays: {out: [3, 7]}, say: 'The first thread of each block stores the total in the place of its block.'},
    {from: 23, to: 23, arrays: {out: [3, 7]}, say: 'The array <code>out</code> is copied back to the CPU’s memory. It has one total for each block.'},
  ],
  after: `<h3>Why set the total to 0?</h3>
<p>Shared memory is not empty at the start. It can still hold numbers from a block that ran there before, also from the last time you ran a program.</p>
<p>The array <code>out</code> does not need this, because it was copied from an array of zeros.</p>
<p>So the program has two barriers, and each one has its reason. The first one stands between the 0 and the adding. The second one stands between the adding and the reading.</p>
<p>Making one number out of many, such as the total of a block, is called a <strong>reduction</strong>.</p>
<p class="takeaway"><strong>Remember:</strong> store a value in each place of shared memory before you read it or add to it.</p>`,
  tryIt: 'Change <code>s[0] = 0</code> to <code>s[0] = 100</code>. What are the two totals now?',
  fix: {
    goal: 'An egg of 60 grams or more is a large one. This program counts the large eggs in two boxes, with one block for each box. Output should show [3 2], but the count of the second box is too large. Change one line.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def large(a, out):
    s = cuda.shared.array(
        1, np.int64)
    i = cuda.grid(1)
    t = cuda.threadIdx.x
    if i == 0:
        s[0] = 0
    cuda.syncthreads()
    if a[i] >= 60:
        cuda.atomic.add(s, 0, 1)
    cuda.syncthreads()
    if t == 0:
        out[cuda.blockIdx.x] = s[0]

eggs = np.array([
  62, 55, 64, 58, 71, 49,
  57, 66, 52, 59, 60, 54
])
a = cuda.to_device(eggs)
zeros = np.zeros(2, np.int64)
out = cuda.to_device(zeros)
large[2, 6](a, out)
print(out.copy_to_host())
`, wanted: '[3 2]',
    hints: ['The second box has 2 large eggs. How many more than 2 does Output show, and where do they come from?', 'Each block has to set its own total to 0. Which threads run the line that does this, and to which block do they belong?'],
    solution: [['    if i == 0:', '    if t == 0:']],
    again: {find: /57, 66, 52, 59, 60, 54/, put: '61, 70, 52, 63, 48, 65', wanted: '[3 4]', words: 'Output shows the wanted counts, but the program is wrong for other boxes. Let each block count its own six eggs.'},
    refuse(source) {
      return {
        inside: 'A barrier stands inside an <code>if</code> or a loop, so some threads can skip it.',
        'before-add': 'No barrier stands between the line that sets the total to 0 and the line that adds. The simulated GPU can still give the right numbers, but on a real GPU a thread may add before the 0 is there.',
        'before-read': 'No barrier stands between the line that adds and the line that reads the total. The simulated GPU can still give the right numbers, but on a real GPU a thread may read before all have added.',
      }[barrierFault(source, sharedName(source))] ?? '';
    },
    pass: 'The first thread of each block sets the total of its own block to 0.',
  },
  done: 'You can work out one total for each block, and you know why it has to start at 0.',
};
