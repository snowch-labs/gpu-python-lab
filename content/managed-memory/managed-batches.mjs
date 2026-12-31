// SPDX-License-Identifier: MIT
import {keep} from '../timeline.mjs';
import {unwaited} from './waits.mjs';

const program = `from numba import cuda
import numpy as np

@cuda.jit
def update(w, g):
    i = cuda.grid(1)
    if i < w.size:
        w[i] -= 0.5 * g[i]

n = 1 << 15
w = cuda.managed_array(
    n, np.float32)
g = cuda.managed_array(
    n, np.float32)
w[:] = 10
g[:] = 2
for k in range(4):
    update[128, 256](w, g)
    cuda.synchronize()
    print(k, w[0])
print(int(w.sum()))
`;
export default {
  id: 'managed-batches', kind: 'task', title: 'Managed batches',
  objective: 'Make a loop on managed memory faster in the model, by waiting only where the CPU needs the data.',
  intro: `<p>A small neural network learns in 4 steps, one batch at a time. In each step the kernel <code>update</code> moves every weight in <code>w</code> a little, by its gradient in <code>g</code>. Both are managed arrays.</p>
<p>To follow the learning, the program prints the first weight after each step. The CPU waits for the GPU before each of these prints.</p>`,
  program,
  fix: {
    goal: `<p>The program is right, but slow in the model. Make it take less than 300 µs in the model:</p>
<ul>
<li>Look at the timeline below Output first. How often do the pages of <code>w</code> cross the link?</li>
<li>Keep the 4 launches of <code>update</code>, and both arrays in managed memory.</li>
</ul>
<p>Only the last line of Output counts: the sum of all weights. The lines above it may go.</p>`,
    program, wanted: [196608], shows: '196608', lines: 1,
    refuse: unwaited,
    timeline: {cards: [{picture: 'rows'}, {picture: 'waited'}], most: 300, refuse: keep({kernel: 4, pagesIn: {min: 4}}), hints: ['There are two things to change, and each alone is not enough. What does the print in each step need from the GPU?', 'The print in each step needs a wait, and each wait sends the pages of <code>w</code> back. Print only the sum, after one wait after the loop.']},
    again: {find: /g\[:\] = 2/, put: 'g[:] = 4', wanted: [65536], words: 'Output shows the wanted sum for these gradients, but not for others. The page put 4 in every place of <code>g</code>, and Output was wrong.'},
    explain(got) {
      if (got.length !== 1) return 'The page looks for one number in the last line of Output, the sum of all weights. Print it last, on a line of its own.';
      if (got[0] === 327680) return 'The sum is 327680, the sum of the weights before any step. Does <code>update</code> run 4 times on <code>w</code>?';
      return `The sum is ${got[0]}. Each of the 32,768 weights starts at 10 and loses 1 in each of the 4 steps, so it is 196608.`;
    },
    solution: [['    cuda.synchronize()\n    print(k, w[0])', 'cuda.synchronize()\n']],
    pass: 'The pages of <code>w</code> move to the GPU once and back once, and the 4 steps run one after the other on the GPU. The run takes 213 µs in the model, against 477 µs.',
  },
  done: 'This was the last page of the chapter “Managed memory”. You can use one managed array on the CPU and the GPU, count the pages that move, and let the CPU wait only where it needs the data.',
};
