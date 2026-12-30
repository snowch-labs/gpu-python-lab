// SPDX-License-Identifier: MIT
import {keep, timelinePicture} from '../timeline.mjs';
import {RUNS} from './runs.mjs';

const run = RUNS.read_once, kept = RUNS.read_once_kept;
export default {
  id: 'read-the-file-once', title: 'Read the file once',
  objective: 'Find reads of the same file that are not needed, and keep its data on the GPU instead.',
  topics: ['redundant reads'],
  intro: `<p>A program adds the numbers of a file to a total on the GPU, five times. It reads the file along the direct path, in each round of the loop.</p>
<p>Line 24 makes the CPU wait for the kernel before the next read. A read from the disk is in no stream, so without that wait it could overwrite <code>d</code> while the kernel still reads it.</p>`,
  program: `from numba import cuda
import numpy as np
from course import model
from course import read_into_gpu

@cuda.jit
def acc(a, out):
    i = cuda.grid(1)
    if i < a.size:
        out[i] += a[i]

model.direct_path = True
n = 1 << 15
x = np.ones(n, np.float32)
x.tofile('/disk/day.bin')
d = cuda.device_array(
    n, np.float32)
out = cuda.to_device(
    np.zeros(n, np.float32))
for k in range(5):
    read_into_gpu('/disk/day.bin',
                  d)
    acc[128, 256](d, out)
    cuda.synchronize()
print(out[:3].copy_to_host())
`, look: [[20, 24]],
  question: 'The run takes 724 µs in the model. What takes most of it?',
  choices: {A: 'The five reads from the disk', B: 'The five kernels', C: 'The copy of out to the GPU'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> Each read takes 119 µs, so five take 594 µs. The five kernels take 100 µs.',
    B: '<strong>Not quite: it is A.</strong> The five kernels take 20 µs each, 100 µs in all. The five reads take 594 µs.',
    C: '<strong>Not quite: it is A.</strong> That copy takes 21 µs, once. The five reads take 594 µs.',
    '': '<strong>The answer is A.</strong> Each read takes 119 µs, so five take 594 µs. The five kernels take 100 µs.',
  },
  timeline: {
    cards: [{picture: 'rows', title: 'The timeline', say: 'The disk and the SMs take turns. The disk’s bars are far longer.'}],
    shows: ['724 µs in the model'],
  },
  mapIntro: 'Watch the rounds of the loop, then the same work with one read.',
  map: {timeline: ({until, data = run, say}) => timelinePicture(data.rows, {total: run.total, until, label: say})},
  places: [
    {from: 18, to: 19, until: run.rows.in[0][1], say: 'The total starts at 0 on the GPU. This is the only copy over the link before the loop.'},
    {from: 21, to: 22, until: run.rows.disk[0][1], say: 'The first read takes 119 µs.'},
    {from: 23, to: 24, until: run.rows.sm[0][1], say: 'The kernel adds the file to the total in 20 µs, and the CPU waits for it.'},
    {from: 20, to: 24, until: run.total, say: 'Each round reads the same bytes again, which the GPU already has in d.'},
    {from: 20, to: 24, until: run.total, data: kept, say: 'Here the file is read once before the loop, on the same scale. The run takes 249 µs.'},
  ],
  after: `<h3>Where does the time go?</h3>
<p>The file does not change between rounds, and <code>d</code> keeps its bytes. So the reads after the first one are <strong>redundant reads</strong>: they fetch again what the GPU already has.</p>
<p>This is data reuse once more, as in the chapter “Where does the time go?”, one step further back. There a copy over the link was not needed, here a read from the disk.</p>
<h3>What removes it</h3>
<ul>
<li>Read what several kernels need once, and keep it in the GPU’s memory.</li>
<li>When the data is too large for the GPU’s memory, read it in parts, and do all the work on one part before the next.</li>
</ul>
<h3>On your own machine (optional)</h3>
<p>Count the reads of a program of yours: from files, from a database, over a network. Data that the GPU needs more than once is cheaper to keep than to fetch again, as long as the GPU’s memory holds it.</p>
<p class="takeaway"><strong>Remember:</strong> in this model a read from the disk costs more than a copy over the link: 100 µs of fixed cost against 10 µs. Read each file once, and keep what the GPU needs.</p>`,
  tryIt: 'Remove line 24, <code>cuda.synchronize()</code>, and run the program. What does the runtime report, and for which lines?',
  fix: {
    goal: 'The kernel adds a file to a total 8 times, and Output should show <code>[8. 8. 8.]</code>. Make the run take less than 400 µs in the model, with the same 8 kernels.',
    program: `from numba import cuda
import numpy as np
from course import model
from course import read_into_gpu

@cuda.jit
def acc(a, out):
    i = cuda.grid(1)
    if i < a.size:
        out[i] += a[i]

model.direct_path = True
n = 1 << 13
x = np.ones(n, np.float32)
x.tofile('/disk/day.bin')
d = cuda.device_array(
    n, np.float32)
out = cuda.to_device(
    np.zeros(n, np.float32))
for k in range(8):
    read_into_gpu('/disk/day.bin',
                  d)
    acc[32, 256](d, out)
    cuda.synchronize()
print(out[:3].copy_to_host())
`,
    wanted: '[8. 8. 8.]',
    hints: ['Look at the row of the disk. Does the file change between the rounds?', 'Read the file once before the loop. The kernels can all use the same <code>d</code>.'],
    solution: [["for k in range(8):\n    read_into_gpu('/disk/day.bin',\n                  d)\n    acc[32, 256](d, out)\n    cuda.synchronize()", "read_into_gpu('/disk/day.bin',\n              d)\nfor k in range(8):\n    acc[32, 256](d, out)\ncuda.synchronize()"]],
    timeline: {cards: [{picture: 'rows'}], most: 400, refuse: keep({kernel: 8, readBytes: {min: 32768}}), hints: ['The file is still read in each round.', 'Move the read before the loop. One wait after the loop is enough then.']},
    again: {find: /range\(8\)/, put: 'range(3)', wanted: '[3. 3. 3.]', words: 'Output shows 8 for 8 rounds, but not the right number for others. The page made it 3 rounds, and Output was wrong.'},
    pass: 'The file is read once instead of 8 times. The run takes about 290 µs in the model instead of 1 ms.',
  },
  done: 'You can find reads that are not needed, and keep data that the GPU uses again.',
};
