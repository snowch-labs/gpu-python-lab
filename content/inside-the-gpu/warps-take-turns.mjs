// SPDX-License-Identifier: MIT
import {oneAndEight} from '../openings.mjs';
import {row, turnsPicture} from '../cycles.mjs';

const one = row('I V7 I V7 I V7 I V7'), other = row('V4 I V7 I V7 I V7 I V3');
export default {
  id: 'warps-take-turns', title: 'Warps take turns',
  objective: 'Run one warp and then eight on the same SM, and compare their cycles.',
  topics: ['scheduler'],
  intro: `<p>An SM is a group of cores that runs the threads of a block. The threads run in groups of 32, called warps, and the threads of a warp run each instruction together. An instruction is one small step of the kernel, such as one multiplication.</p>
<p>A cycle is one tick of the GPU’s clock. The model GPU on this page counts the cycles of each launch.</p>
<p>The kernel works out how much money is saved after 20 years, when it grows by 5% each year. So each thread multiplies 20 times, one after the other.</p>
<ul>
<li>Line 13 lets the loop go round twice: first with 32 savings, then with 256.</li>
<li>Line 16 starts one thread for each of them. That is one warp the first time, and 8 warps the second time.</li>
</ul>
${oneAndEight}`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def grow(m, rate):
    i = cuda.grid(1)
    v = m[i]
    for year in range(20):
        v = v * rate
    m[i] = v

rate = np.float32(1.05)
for n in (32, 256):
    m = np.full(n, 100, np.float32)
    m = cuda.to_device(m)
    grow[1, n](m, rate)
    print(m.copy_to_host()[-1])
`, look: [[8, 9], [13, 13], [16, 16]],
  question: 'The launch with one warp takes about 950 cycles. How many cycles does the launch with 8 warps take, on the same SM?',
  choices: {A: 'about 980', B: 'about 3,800', C: 'about 7,600'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> A warp spends most cycles waiting. While one warp waits, the SM starts an instruction of another. So 8 warps do 8 times the work in almost the same cycles.',
    B: '<strong>Not quite: it is A.</strong> A warp spends most cycles waiting. While one warp waits, the SM starts an instruction of another. So 8 warps do 8 times the work in almost the same cycles.',
    C: '<strong>Not quite: it is A.</strong> The warps do not run one after the other. While one warp waits, the SM starts an instruction of another. So 8 warps take almost the same cycles as one.',
    '': '<strong>The answer is A.</strong> A warp spends most cycles waiting. While one warp waits, the SM starts an instruction of another. So 8 warps do 8 times the work in almost the same cycles.',
  },
  cycles: {
    intro: 'Each box is one cycle, a part of the loop in lines 8 and 9. A tall box: the warp starts a multiplication.',
    cards: [
      {picture: 'turns', launch: 0, title: 'One warp', say: 'The warp starts a multiplication, and then waits 7 cycles for the result.'},
      {picture: 'turns', launch: 1, title: '8 warps', say: 'Two of the 8 warps. One starts its multiplication while the other waits.'},
    ],
    shows: [/^9\d\d cycles$/, /^(9\d\d|1,0\d\d) cycles$/],
  },
  mapIntro: 'Watch the loop, cycle by cycle. Each box is one cycle, and a tall box is a cycle in which a warp starts a multiplication.',
  map: {cycles: ({rows, upto, say}) => turnsPicture(rows.map((steps, i) => ({name: `warp ${i * 4}`, steps})), {upto, label: say, foot: '32 cycles of the loop'})},
  places: [
    {from: 16, to: 16, rows: [one], upto: 0, say: 'The first launch has 32 threads in one block. That is one warp, and it has the SM to itself.'},
    {from: 9, to: 9, rows: [one], upto: 8, say: 'The warp starts a multiplication. The next one needs its result, and the result comes 8 cycles later. So the warp waits 7 cycles.'},
    {from: 8, to: 9, rows: [one], upto: 32, say: 'Each round of the loop is like this: one cycle to start, and 7 cycles to wait. In those 7 cycles the SM starts nothing.'},
    {from: 16, to: 16, rows: [one, other], upto: 0, say: 'The second launch has 256 threads: 8 warps. An SM has 4 <strong>schedulers</strong>. A scheduler chooses which warp starts an instruction. Each has 2 of the 8 warps, and here warps 0 and 4 share one.'},
    {from: 9, to: 9, rows: [one, other], upto: 8, say: 'Warp 0 starts its multiplication and waits. Meanwhile the scheduler lets warp 4 start its own.'},
    {from: 8, to: 9, rows: [one, other], upto: 32, say: 'So it goes on. Neither warp has to wait for the other, because their tall boxes stand in different cycles.'},
  ],
  after: `<h3>Why does a GPU want so many threads?</h3>
<p>One warp leaves an SM with nothing to do in most cycles. More warps fill these cycles. The SM keeps many warps at the same time and can change from one to another in each cycle.</p>
<p>This goes well as long as there are free cycles. With very many warps, a warp that is ready has to wait for its turn, and the launch takes longer.</p>
<h3>On your own machine (optional)</h3>
<p>On a real GPU, NVIDIA’s profiler Nsight Compute reports, for each kernel, its time and why its warps waited.</p>
<p><a href="https://docs.nvidia.com/nsight-compute/">NVIDIA’s documentation of Nsight Compute</a></p>
<p class="takeaway"><strong>Remember:</strong> while one warp waits, another can work. So many warps take hardly longer than one.</p>`,
  tryIt: 'Change 256 in line 13 to 1024. That is 32 times the work of the first launch. How many times the cycles does it take?',
  fix: {
    goal: 'This program doubles 512 numbers with 32 threads, and each thread doubles 16 numbers, one after the other. Output is right, but one warp has to do everything. Change line 15 so that each thread doubles one number. The launch should take fewer than 1,100 cycles.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def double(a, out, each):
    i = cuda.grid(1)
    for k in range(each):
        p = i * each + k
        out[p] = a[p] * 2

a = np.ones(512, np.float32)
a = cuda.to_device(a)
out = cuda.device_array_like(a)

double[1, 32](a, out, 16)
print(out.copy_to_host().sum())
`, wanted: '1024.0',
    hints: ['Output should show 1024.0: 512 numbers, each 1 × 2. The number of threads times <code>each</code> must be 512.', 'With 1 for <code>each</code>, the launch needs a thread for each of the 512 numbers.'],
    cycles: {
      most: 1100,
      cards: [{picture: 'share', title: 'The first warp'}],
      hints([{blockCount}], tries) {
        // Blocks of a few threads give each few threads a warp of their own.
        if (blockCount > 16) return `The launch has ${blockCount} small blocks, and each block takes a warp of its own. Put 32 threads or more in a block, so that the warps are full.`;
        return tries ? 'With 1 for <code>each</code>, the launch needs a thread for each of the 512 numbers.' : 'More warps can work while others wait. How many threads does the launch need when each doubles one number?';
      },
    },
    solution: [['double[1, 32](a, out, 16)', 'double[1, 512](a, out, 1)']],
    again: {find: /np\.ones\(512, np\.float32\)/, put: 'np.ones(512, np.float32) * 3', wanted: '3072.0', words: 'Output shows the wanted text, but not from the numbers in <code>a</code>. The page put 3 in every place, and Output was wrong.'},
    pass: 'Now many warps share the work, and while one waits for memory the others go on. One warp needed about 2,500 cycles.',
  },
  done: 'You know how the warps on an SM take turns, and why a GPU wants many threads.',
};
