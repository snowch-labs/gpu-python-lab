// SPDX-License-Identifier: MIT
import {keep, varyPicture} from '../timeline.mjs';
import {unwaited} from './waits.mjs';

// The totals of the run, from model.vary: the fixed cost of a page in µs, and the time of the whole run.
const VALUES = [[0, 36.6], [10, 116.6], [20, 196.6], [30, 276.6], [40, 356.6]].map(([value, totalUs]) => ({value, totalUs}));
const chart = (upto, say) => varyPicture({name: 'fault_us', set: 20, values: VALUES.slice(0, upto)}, {label: say, unit: 'µs'});
export default {
  id: 'pages-that-move', title: 'Pages that move',
  objective: 'Count the pages of managed memory that move, and see what each costs in the model against one copy.',
  topics: ['page migration'],
  intro: `<p>In the model, managed memory moves in pages of 64 KB. Each page that moves costs a fixed time, <code>fault_us</code>, and then its bytes over the link. The model sets <code>fault_us</code> to 20 µs, a number chosen for teaching.</p>
<p>The array <code>m</code> holds 256 KB, so it has 4 pages. The kernel adds 1 to every number.</p>
<p>Lines 15 and 16 ask for the whole run again, with <code>fault_us</code> at 0, 10, 20, 30 and 40 µs. A chart below Output shows the times.</p>`,
  program: `from numba import cuda
import numpy as np
from course import model

@cuda.jit
def work(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] += 1

n = 1 << 16
m = cuda.managed_array(
    n, np.float32)
m[:] = 1
model.vary('fault_us', 0, 40,
           steps=5)
work[256, 256](m)
cuda.synchronize()
print(m[:3])
`, look: [[12, 18]],
  question: 'Each 10 µs more of <code>fault_us</code> makes the whole run longer by how much?',
  choices: {A: '10 µs', B: '40 µs', C: '80 µs'}, right: 'C',
  why: {
    C: '<strong>Yes, C.</strong> The 4 pages move to the GPU before the kernel, and back after the wait. That is 8 moves, and each pays <code>fault_us</code>.',
    A: '<strong>Not quite: it is C.</strong> The cost is not paid once for the array. Each of its 4 pages pays it, on the way to the GPU and on the way back.',
    B: '<strong>Not quite: it is C.</strong> The 4 pages pay it on the way to the GPU, and again after the wait, on the way back.',
    '': '<strong>The answer is C.</strong> The 4 pages move to the GPU before the kernel, and back after the wait. That is 8 moves, and each pays <code>fault_us</code>.',
  },
  timeline: {
    cards: [{picture: 'vary', title: 'The whole run, for each fault_us', unit: 'µs', say: 'The ring is the run with the model’s own 20 µs. Each step of 10 µs adds 80 µs.'}],
    shows: ['5 values'],
  },
  mapIntro: 'Watch the chart fill, one cost of a page at a time. A dot is the time of the whole run in the model.',
  map: {timeline: ({upto, say}) => chart(upto, say)},
  places: [
    {from: 15, to: 16, upto: 3, say: 'With the model’s own 20 µs a page, the run takes 197 µs: 8 moves of a page, and a kernel of 20 µs.'},
    {from: 17, to: 17, upto: 1, say: 'At 0 µs a page only the bytes count. The 4 pages cross the link in 8 µs each way, and the run takes 37 µs.'},
    {from: 18, to: 18, upto: 5, say: 'The wait sends the 4 pages back. So each 10 µs of the cost of a page is paid 8 times, and adds 80 µs.'},
  ],
  after: `<h3>Where does the time go?</h3>
<p>A page that moves between the CPU’s memory and the GPU’s memory is a <strong>page migration</strong>. In this model each one pays a fixed 20 µs, and then its bytes.</p>
<p>A copy of the same 256 KB pays its fixed cost of 10 µs once. So for an array that a kernel uses whole, the pages cost more than a copy here: 4 pages take 88 µs each way. One copy takes 18 µs on the link, and 31 µs with the CPU’s own copy of an ordinary array.</p>
<p>These numbers are the model’s, chosen for teaching. On a real GPU the cost of a page depends on the GPU and its driver.</p>
<h3>What removes it</h3>
<ul>
<li>Put data that a kernel only reads in an ordinary GPU array, with one copy.</li>
<li>Do not let the CPU wait between kernels without need: in this model each wait sends the changed pages back. On a real GPU, keep the CPU away from the array between kernels.</li>
</ul>
<p>A real GPU can also move many pages at once, and a program can ask it to move them before a kernel needs them. Numba has no call for that, and this course does not show it.</p>
<h3>On your own machine (optional)</h3>
<p>Nsight Systems can record each move of managed memory, and how long it took. Compare them with the time of one copy of the same bytes. NVIDIA’s CUDA programming guide says how a program asks for pages ahead of use, with a call of CUDA C++.</p>
<p><a href="https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#unified-memory-programming">NVIDIA’s CUDA programming guide on unified memory</a></p>
<p class="takeaway"><strong>Remember:</strong> each page that moves pays a fixed cost. In this model, one copy is cheaper than many pages for data that a kernel reads whole.</p>`,
  tryIt: 'Make the array 4 times smaller, <code>n = 1 &lt;&lt; 14</code> on line 11, and 64 blocks on line 17. How much does each 10 µs of <code>fault_us</code> add now?',
  fix: {
    goal: 'The kernel <code>twice</code> only reads <code>x</code>, and writes <code>y</code>. Both are managed arrays, so the 4 pages of <code>x</code> move to the GPU one by one. Make the run take less than 160 µs in the model, with the same kernel. Output should show <code>[6. 6. 6.]</code>.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def twice(x, y):
    i = cuda.grid(1)
    if i < x.size:
        y[i] = 2 * x[i]

n = 1 << 16
x = cuda.managed_array(
    n, np.float32)
x[:] = 3
y = cuda.managed_array(
    n, np.float32)
twice[256, 256](x, y)
cuda.synchronize()
print(y[:3])
`,
    wanted: '[6. 6. 6.]',
    hints: ['Does the kernel still get 3 in every place of <code>x</code>?', 'Keep the kernel as it is. Only the way <code>x</code> reaches the GPU changes.'],
    refuse: unwaited,
    solution: [['x = cuda.managed_array(\n    n, np.float32)\nx[:] = 3', 'x = cuda.to_device(\n    np.full(n, 3, np.float32))\n']],
    timeline: {cards: [{picture: 'rows'}], most: 160, refuse: (source, reply) => keep({kernel: 1})(source, reply)
      || (/^n\s*=\s*(1\s*<<\s*16|65536)\s*(#.*)?$/m.test(source) ? '' : 'Keep <code>n = 1 &lt;&lt; 16</code>. The goal is for the same 256 KB of <code>x</code>, in fewer moves.'), hints: ['Look at the timeline. Which pages move to the GPU, and does the kernel change them?', 'The kernel reads all of <code>x</code>. In this model one copy of 256 KB costs less than 4 pages.']},
    again: {find: /y\[i\] = 2 \* x\[i\]/, put: 'y[i] = 3 * x[i]', wanted: '[9. 9. 9.]', words: 'Output shows the wanted numbers for this kernel, but not for another. The page made it 3 times each number, and Output was wrong.'},
    pass: '<code>x</code> now crosses the link in one copy, and only the pages of <code>y</code> move, back to the CPU. The run takes 140 µs in the model, against 197 µs.',
  },
  done: 'You can count the pages of managed memory that move, and see when one copy costs less in the model.',
};
