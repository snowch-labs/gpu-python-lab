// SPDX-License-Identifier: MIT
import {keep} from '../timeline.mjs';
const program = `from numba import cuda
import numpy as np
from course import model
from course import read_into_gpu

@cuda.jit
def scale(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] *= 2

n = 1 << 15
t = np.float32
for k in range(4):
    x = np.full(n, k, t)
    x.tofile(f'/disk/{k}.bin')
# Choose the path of the reads.
d = cuda.device_array(4 * n, t)
for k in range(4):
    name = f'/disk/{k}.bin'
    g = d[k * n:(k + 1) * n]
    x = np.fromfile(name, t)
    g.copy_to_device(x)
scale[512, 256](d)
for k in range(4):
    p = d[k * n:k * n + 1]
    print(int(p.copy_to_host()[0]))
`;
export default {
  id: 'four-days', kind: 'task', title: 'Four days of data',
  objective: 'Bring four files from the disk into one GPU array along the faster path, and check that every day arrives.',
  intro: `<p>Four files hold the data of four days, 128 KB each. Every number of day k is k, so that each day is easy to check.</p>
<p>The program reads the files one after the other into the four parts of one GPU array, doubles everything, and prints the first number of each day.</p>`,
  program,
  fix: {
    goal: `<p>The program is right, but slow. Make it take less than 560 µs in the model:</p>
<ul>
<li>Look at the timeline below Output first. What happens to each file between the disk and the GPU?</li>
<li>Keep the four files, the array <code>d</code> and the kernel <code>scale</code>.</li>
</ul>
<p>The last four lines of Output show the first number of each day, doubled.</p>`,
    program, wanted: [0, 2, 4, 6], shows: '0\n2\n4\n6', lines: 4,
    timeline: {cards: [{picture: 'rows'}, {picture: 'waited'}], most: 560, refuse: keep({readBytes: {min: 524288}}), hints: ['Each file stops in the CPU’s memory, and is copied twice there before it crosses the link.', 'Turn on <code>model.direct_path</code> where line 17 says, and read each file into its part <code>g</code> with <code>read_into_gpu</code>.']},
    again: {find: /np\.full\(n, k, t\)/, put: 'np.full(n, k + 1, t)', wanted: [2, 4, 6, 8], words: 'Output shows the wanted numbers, but not from the files. The page added 1 to every number in the files, and Output was wrong.'},
    explain(got) {
      if (got.length !== 4) return 'The page looks for four numbers in the last four lines of Output, one for each day. Leave the printing as it is.';
      if (got.join() === '0,1,2,3') return 'Output shows the days before the kernel. Does <code>scale</code> run on all of <code>d</code>, after the reads?';
      if (got.some(v => v === 0) && got.join() !== '0,2,4,6') return `Output shows ${got.join(', ')}. A day that shows 0 is missing from <code>d</code>. Does each file go into its own part <code>g</code>?`;
      return `Output shows ${got.join(', ')}. Day k holds k, and doubled it is 2k: 0, 2, 4 and 6.`;
    },
    solution: [['# Choose the path of the reads.', 'model.direct_path = True'], ['    x = np.fromfile(name, t)\n    g.copy_to_device(x)', '    read_into_gpu(\n        name, g)']],
    pass: 'The four files go straight from the disk into their parts of <code>d</code>. The run takes about 535 µs in the model instead of 644 µs, and the disk’s fixed cost is most of what is left.',
  },
  done: 'This was the last page of the chapter “From a disk”, and of the part “Getting data to the GPU”. You can follow data from a disk to the GPU, and choose the shorter path.',
};
