// SPDX-License-Identifier: MIT
import {keep} from '../timeline.mjs';
const program = `from numba import cuda
import numpy as np
from course import model

@cuda.jit
def add(x, w):
    i = cuda.grid(1)
    if i < x.size:
        x[i] += w[i]

n = 1 << 15
w = np.ones(n, np.float32)
x = np.zeros(n, np.float32)
dw = cuda.device_array_like(w)
dx = cuda.device_array_like(x)
for k in range(6):
    model.prepare(w)
    dw.copy_to_device(w)
    model.prepare(x)
    dx.copy_to_device(x)
    add[128, 256](dx, dw)
    dx.copy_to_host(x)
print(x[:2])
`;
export default {
  id: 'profile-and-fix', kind: 'task', title: 'Profile and fix',
  objective: 'Find the busiest part of a whole run in its profile, and give it less to do.',
  intro: `<p>A small neural network adds its weights <code>w</code> to a batch <code>x</code> in each of 6 steps. The weights are the same in every step.</p>
<p>Before each array goes to the GPU, the CPU gets it ready with <code>model.prepare</code>. In the model that takes 200 µs for each MB.</p>`,
  program,
  fix: {
    goal: `<p>The program is right, but it takes 793 µs in the model. Make it take less than 650 µs:</p>
<ul>
<li>Look at the profile below Output first. Which part is busiest, and with what work?</li>
<li>Keep the 6 steps and the kernel <code>add</code>. In each step, the CPU still prepares <code>x</code> with <code>model.prepare</code>, copies it to the GPU and copies it back. Prepare <code>w</code> before its first copy.</li>
</ul>
<p>The last line of Output shows the first two numbers of <code>x</code>.</p>`,
    program, wanted: [6, 6], shows: '[6. 6.]', lines: 1,
    timeline: {cards: [{picture: 'engines'}, {picture: 'rows'}], most: 650, refuse: keep({kernel: 6, out: 6, cpu: {min: 7}, cpuBytes: {min: 7 * 4 * (1 << 15)}, in: {min: 7}}),
      hints: ['The CPU and the copies to the GPU are the busiest parts. Which of their work is the same in every step?', 'The weights do not change. Prepare <code>w</code> and copy it to the GPU once, before the loop.']},
    again: {find: /range\(6\)/, put: 'range(4)', wanted: [4, 4], words: 'Output shows 6 for 6 steps, but not the right numbers for others. The page made it 4 steps, and Output was wrong.'},
    explain(got) {
      if (got.length !== 2) return 'The page looks for two numbers in the last line of Output, the first two of <code>x</code>. Leave the last line as it is.';
      if (got[0] === 0) return 'The numbers are still 0. Does <code>x</code> go through <code>add</code> in each step, and back to the CPU?';
      return `The numbers are ${got.join(' and ')}. Each step adds 1 to every number of <code>x</code>, so after 6 steps they are 6.`;
    },
    solution: [['for k in range(6):\n    model.prepare(w)\n    dw.copy_to_device(w)', 'model.prepare(w)\ndw.copy_to_device(w)\nfor k in range(6):']],
    pass: 'The weights cross the link once, and the CPU prepares them once. The run takes 564 µs in the model instead of 793 µs.',
  },
  done: 'This was the last page of the chapter “Profiling a whole program”. You can read the profile of a whole run, time each part of a step with events, and speed up the part with the largest share.',
};
