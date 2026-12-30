// SPDX-License-Identifier: MIT
import {keep} from '../timeline.mjs';
const program = `from numba import cuda
import numpy as np
from course import model

@cuda.jit
def work(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] = a[i] * 2 + 1

n = 1 << 15
h = np.empty(
    4 * n, np.float32)
h[:] = 1
d = cuda.device_array(
    4 * n, np.float32)
ss = [cuda.stream(), cuda.stream()]
for k in range(4):
    s = ss[k % 2]
    c = h[k * n:(k + 1) * n]
    g = d[k * n:(k + 1) * n]
    model.prepare(c)
    g.copy_to_device(c)
    work[128, 256](g)
    g.copy_to_host(c)
cuda.synchronize()
print(int(h.sum()))
`;
export default {
  id: 'hide-the-copies', kind: 'task', title: 'Hide the copies',
  objective: 'Make the CPU, the link and the SMs work at the same time, with pinned memory and streams.',
  intro: `<p>A program works on data in four pieces of 128 KB. For each piece the CPU first gets it ready, then the GPU copies it in, runs a kernel on it and copies it back.</p>
<p><code>model.prepare(c)</code> on line 22 stands for the CPU’s work on a piece, such as unpacking it. In the model it takes 200 µs for each MB, and changes nothing.</p>`,
  program,
  fix: {
    goal: `<p>The program is right, but each part of the machine waits for the others. Make it take less than 200 µs in the model:</p>
<ul>
<li>Look at the timeline below Output first. Which rows wait, and for what?</li>
<li>Keep the four pieces, the call to <code>model.prepare</code> and the kernel <code>work</code>.</li>
</ul>
<p>The last line of Output shows the sum of all numbers after the kernel.</p>`,
    program, wanted: [393216], shows: '393216', lines: 1,
    timeline: {cards: [{picture: 'rows'}, {picture: 'waited'}], most: 200, refuse: keep({cpu: 4, cpuBytes: {min: 524288}, in: 4, out: 4, kernel: 4}), hints: ['There are two things to change. Each alone is not enough: the CPU waits for copies from pageable memory, and copies wait in the default stream.', 'Make <code>h</code> in pinned memory, and put both copies and the launch of each piece in its stream <code>s</code>.']},
    again: {find: /h\[:\] = 1/, put: 'h[:] = 2', wanted: [655360], words: 'Output shows the wanted number for an array of ones, but not for others. The page put 2 in every place, and Output was wrong.'},
    explain(got) {
      if (got.length !== 1) return 'The page looks for one number in the last line of Output, the sum. Leave the last line as it is.';
      if (got[0] === 131072) return 'The sum is 131072, the sum of the numbers before the kernel. Does every piece go through <code>work</code>, and back to <code>h</code>?';
      return `The sum is ${got[0]}. Each of the 131,072 numbers starts as 1 and becomes 3, so it is 393216.`;
    },
    solution: [['h = np.empty(', 'h = cuda.pinned_array('], ['    g.copy_to_device(c)\n    work[128, 256](g)\n    g.copy_to_host(c)', '    g.copy_to_device(c, stream=s)\n    work[128, 256, s](g)\n    g.copy_to_host(c, stream=s)']],
    pass: 'The CPU gets the next piece ready while the link and the SMs work on the ones before. The run takes about 150 µs in the model instead of 320 µs.',
  },
  done: 'This was the last page of the chapter “Copy while the GPU works”. You can copy from pinned memory, overlap copies with kernels in streams, and order streams with events.',
};
