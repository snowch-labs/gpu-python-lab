// SPDX-License-Identifier: MIT
import {blockPicture} from '../block-warps.mjs';

const map = {sm: 40, rows: ['lane']};
const none = '0 0 0 … 0', half = '0 1 2 … 31  0 0 … 0', full = '0 1 2 … 31  0 1 … 7';
export default {
  id: 'cut-into-warps', title: 'A block is cut into warps',
  objective: 'See how an SM cuts a block into warps of 32 threads, and runs a line for a whole warp at once.',
  topics: ['warp'],
  intro: `<p>Threads start in blocks, and one SM, a group of cores, runs all threads of a block. But the SM does not run one thread through the whole kernel before the next. The SM cuts a block into groups of up to 32 threads. Such a group is called a <strong>warp</strong>. The SM gives a warp one line of the kernel, and all its threads run that line together, side by side. Then the warp gets the next line.</p>
<p>How many cores an SM has depends on the GPU, often 64 or 128. An SM can hold more threads than it has cores, because its warps take turns.</p>
<figure class="intro-picture">${blockPicture(map, {values: {lane: none}}, 'An SM with one block of 40 threads. Warp 0 has the threads 0 to 31. Warp 1 has the threads 32 to 39, and 24 of its places are empty.')}
<figcaption>Each small box is a thread, not a core. A grey box is an empty place in a warp.</figcaption></figure>
<ul>
<li>Line 11: <code>[1, 40]</code> starts one block of 40 threads.</li>
<li>Line 6 gives each thread its number, <code>i</code>.</li>
<li>Line 7: <code>cuda.laneid</code> is the place of the thread in its warp. The GPU gives it, from 0 to 31.</li>
<li>Line 12 shows the places from 28 on, for the last twelve threads.</li>
</ul>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def place(lane):
    i = cuda.grid(1)
    lane[i] = cuda.laneid

values = np.zeros(40, np.int32)
lane = cuda.to_device(values)
place[1, 40](lane)
print(lane.copy_to_host()[28:])
`, look: [[7, 7], [11, 11]],
  question: 'The block has 40 threads. What will Output show for the threads 28 to 39?',
  choices: {A: '[28 29 30 31 32 33 34 35 36 37 38 39]', B: '[28 29 30 31  0  1  2  3  4  5  6  7]', C: '[28 29 30 31  0  0  0  0  0  0  0  0]'}, right: 'B',
  why: {
    A: '<strong>Not quite: it is B.</strong> A warp has at most 32 threads, so the block is cut into two warps. Thread 32 is the first thread of warp 1, and its place there is 0.',
    B: '<strong>Yes, B.</strong> Warp 0 has the threads 0 to 31. Thread 32 is the first thread of warp 1, so its place starts again at 0.',
    C: '<strong>Not quite: it is B.</strong> The threads 32 to 39 run too, in a second warp. Their places in that warp are 0 to 7.',
    '': '<strong>The answer is B.</strong> Warp 0 has the threads 0 to 31. Thread 32 is the first thread of warp 1, so its place starts again at 0.',
  },
  mapIntro: 'Watch which warp the SM gives each line to. A thread’s place in its warp is written in the GPU’s memory. In the GPU a line becomes several small steps, and the warps take turns at each step. The picture shows a whole line for each warp.',
  map,
  places: [
    {from: 11, to: 11, values: {lane: none}, say: 'This line starts one block of 40 threads on an SM. The SM cuts it into two warps. Warp 0 has the threads 0 to 31, and warp 1 has the threads 32 to 39.'},
    {from: 6, to: 6, warp: 0, values: {lane: none}, more: true, say: 'The SM gives this line to warp 0. Its 32 threads run the line together, and each gets its own number <code>i</code>.'},
    {from: 6, to: 6, warp: 1, values: {lane: none}, say: 'Then the SM gives the same line to warp 1, and its 8 threads run it together.'},
    {from: 7, to: 7, warp: 0, values: {lane: half}, more: true, say: 'Now warp 0 gets the next line. Each of its threads stores its place in the warp, from 0 to 31.'},
    {from: 7, to: 7, warp: 1, values: {lane: full}, say: 'Then warp 1 runs this line. Its places start again at 0, so the threads 32 to 39 store 0 to 7.'},
    {from: 12, to: 12, values: {lane: full}, say: 'When both warps have ended, the array is copied to the CPU’s memory, and its places from 28 on are shown.'},
  ],
  after: `<h3>Why warps?</h3>
<p>The threads of a warp run the same line, each with its own numbers. So the SM needs to read and start each step only once for 32 threads. In the GPU a line of Python becomes several small steps, and the warp runs them one at a time.</p>
<p>A warp never mixes the threads of two blocks. A block of 40 threads leaves 24 places of its second warp empty. So a block of 32, 64 or 128 threads leaves no place empty.</p>
<p>Do not count on the order of the warps. Here the simulated GPU gives each small step to warp 0, and then to warp 1. A real GPU may run warp 1 first, or let warp 0 run several lines ahead.</p>
<p class="takeaway"><strong>Remember:</strong> an SM cuts a block into warps of up to 32 threads. It gives a warp one line at a time, and all threads of the warp run that line together.</p>`,
  tryIt: 'Change <code>[1, 40]</code> to <code>[2, 20]</code>. Decide first what Output will show, then run the program.',
  fix: {
    goal: 'This program should show the number of the warp of the threads in <code>pick</code>, because <code>[pick]</code> takes the places whose numbers are in <code>pick</code>. That is 0 for the threads 0 to 31, then 1, then 2. But it shows the place of each thread in its warp. Change one line. In Python, <code>//</code> divides and drops what is left over, and <code>%</code> gives what is left over.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def group(warp):
    i = cuda.grid(1)
    warp[i] = i % 32

values = np.zeros(70, np.int32)
warp = cuda.to_device(values)
group[1, 70](warp)
pick = [0, 31, 32, 63, 64, 69]
print(warp.copy_to_host()[pick])
`, wanted: '[0 0 1 1 2 2]',
    hints: ['In the program that you were given, Output shows 31 and then 0 again. Is that the number of a warp, or the place in it?', 'The number of the warp is how many times 32 fits into <code>i</code>. The goal says which sign gives that.'],
    solution: [['    warp[i] = i % 32', '    warp[i] = i // 32']],
    again: {find: /pick *= *\[[^\]\n]*\]/, put: 'pick = [40, 10, 66, 33, 1]', wanted: '[1 0 2 1 0]', words: 'Output shows the wanted text, but not for other threads. The page ran it again for the threads 40, 10, 66, 33 and 1, and Output was wrong.'},
    pass: 'The threads 0 to 31 are warp 0, the threads 32 to 63 are warp 1, and the threads 64 to 69 are warp 2.',
  },
  done: 'You know that an SM runs a block in warps of 32 threads.',
};
