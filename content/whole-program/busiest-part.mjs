// SPDX-License-Identifier: MIT
import {enginesPicture, keep, timelinePicture} from '../timeline.mjs';
import {RUNS} from './runs.mjs';

const run = RUNS.loop, profile = {totalUs: run.total, engines: run.engines};
export default {
  id: 'busiest-part', title: 'The busiest part',
  objective: 'Read how long each part of the machine worked in a whole run, and find the part where less work saves the most.',
  topics: ['profile'],
  intro: `<p>Times in this course come from a model with numbers we chose. They are not measurements of any GPU, disk or NVIDIA product. Where the course follows NVIDIA’s public documentation, it is not NVIDIA’s software and may differ from it. Check NVIDIA’s documentation before relying on any behaviour.</p>
<p>A neural network learns from its data in batches, one piece at a time. A program that feeds it has many parts: the CPU gets each batch ready, the link copies it, and the GPU works on it.</p>
<p>This part times whole programs in the model of a machine from the part “Getting data to the GPU”. In this model a kernel takes a fixed 20 µs, whatever it does.</p>
<p>Here the program feeds 8 batches of 128 KB to a small kernel. <code>model.prepare(h)</code> on line 15 stands for the CPU’s work on a batch, such as unpacking it. It takes 200 µs for each MB in the model.</p>`,
  program: `from numba import cuda
import numpy as np
from course import model

@cuda.jit
def scale(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] = a[i] * 0.5 + 1

n = 1 << 15
h = np.ones(n, np.float32)
d = cuda.device_array_like(h)
for k in range(8):
    model.prepare(h)
    d.copy_to_device(h)
    scale[128, 256](d)
    d.copy_to_host(h)
print(h[:2])
`, look: [[14, 18]],
  question: 'Which part of the machine works for the longest time in this run?',
  choices: {A: 'The SMs, which run the kernel', B: 'The CPU', C: 'The copies to the GPU'}, right: 'B',
  why: {
    B: '<strong>Yes, B.</strong> The CPU prepares each batch, and it also copies each batch into and out of a buffer of the driver. That is 305 µs of the 691 in the model.',
    A: '<strong>Not quite: it is B.</strong> The 8 kernels take 20 µs each, 160 µs in all. The CPU works for 305 µs: it prepares each batch, and copies it too.',
    C: '<strong>Not quite: it is B.</strong> The copies to the GPU take 113 µs in all. The CPU works for 305 µs: it prepares each batch, and copies it too.',
    '': '<strong>The answer is B.</strong> The CPU prepares each batch, and it also copies each batch into and out of a buffer of the driver. That is 305 µs of the 691 in the model.',
  },
  timeline: {
    cards: [
      {picture: 'engines', title: 'How busy each part was', say: 'The CPU works for 44% of the run, more than any other part. The SMs work for 23%.'},
      {picture: 'rows', title: 'The timeline', say: 'Each step is the same row of bars: the CPU, a copy, the kernel, a copy back.'},
    ],
    shows: ['691 µs in the model', '691 µs in the model'],
  },
  mapIntro: 'Watch the first step of the loop on the timeline of the model, and then the whole run in one picture.',
  map: {timeline: ({until, whole, say}) => whole ? enginesPicture(profile, {label: say}) : timelinePicture(run.rows, {total: run.total, until, label: say})},
  places: [
    {from: 15, to: 15, until: run.rows.cpu[0][1], say: 'The CPU prepares the first batch of 128 KB. In the model this takes 25 µs.'},
    {from: 16, to: 16, until: run.rows.in[0][1], say: 'The CPU first copies the batch into a buffer of the driver, in 7 µs. Then the batch crosses the link in 14 µs.'},
    {from: 17, to: 17, until: run.rows.sm[0][1], say: 'The kernel takes its fixed 20 µs. Only now do the SMs work.'},
    {from: 18, to: 18, until: run.rows.cpu[2][1], say: 'The batch crosses back in 14 µs, and the CPU copies it out of the driver’s buffer. One step took 86 µs.'},
    {from: 14, to: 18, until: run.total, say: 'The loop does the same 8 times. The whole run takes 691 µs in the model.'},
    {from: 14, to: 19, whole: true, say: 'Over the whole run the CPU works for 305 µs, 44% of it. The SMs work for 160 µs, 23%, and each copy engine for 113 µs, 16%.'},
  ],
  after: `<h3>Where does the time go?</h3>
<p>A <strong>profile</strong> of a whole run says how long each part of the machine worked, and how long it had nothing to do. Here the CPU works for 305 µs of the 691.</p>
<p>200 µs of it is the CPU’s own work on the batches. The other 105 µs are its copies into and out of the driver’s buffer, because <code>h</code> is in pageable memory.</p>
<p>The parts here take turns, so the run is as long as all their work together. The busiest part has the largest share of it, so giving it less to do saves the most.</p>
<h3>What removes it</h3>
<p>Give the busiest part less to do. Here that is the CPU: less work on each batch, or copies from pinned memory, which the CPU does not copy first, as in the chapter “Copy while the GPU works”.</p>
<p>A faster kernel would change little. The SMs work for only 23% of the run.</p>
<h3>On your own machine (optional)</h3>
<p>NVIDIA’s profiler, Nsight Systems, records a whole run of a program, for example with <code>nsys profile python my_program.py</code>. Its timeline has rows for the CPU’s threads, the copies and the kernels. Look first for the row that is full, and for the rows with gaps.</p>
<p><a href="https://docs.nvidia.com/nsight-systems/">NVIDIA’s documentation of Nsight Systems</a></p>
<p class="takeaway"><strong>Remember:</strong> profile the whole run before you change anything. Less work for the busiest part saves the most.</p>`,
  tryIt: 'Take the CPU’s work away: delete <code>model.prepare(h)</code> on line 15. Which part is busiest now?',
  fix: {
    goal: 'The program feeds 8 batches to the kernel and adds up the results. Output should show <code>393216.0</code>. Make the run take less than 800 µs in the model. Keep the 8 batches, <code>model.prepare</code> of each batch and the kernel. Look at the profile below Output first.',
    program: `from numba import cuda
import numpy as np
from course import model

@cuda.jit
def scale(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] = a[i] * 0.5 + 1

n = 1 << 15
data = np.ones(8 * n, np.float64)
d = cuda.device_array(
    n, np.float32)
total = 0.0
for k in range(8):
    b = data[k * n:(k + 1) * n]
    model.prepare(b)
    d.copy_to_device(
        b.astype(np.float32))
    scale[128, 256](d)
    total += d.copy_to_host().sum()
print(total)
`,
    wanted: '393216.0',
    hints: ['Does every batch go through the kernel, and is its sum added to <code>total</code>?', 'Each batch <code>b</code> should be prepared, copied, scaled and added once.'],
    solution: [['8 * n, np.float64)', '8 * n, np.float32)']],
    timeline: {cards: [{picture: 'engines'}, {picture: 'rows'}], most: 800, refuse: (source, reply) => keep({cpu: 8, cpuBytes: {min: 1048576}, kernel: 8, in: 8})(source, reply)
      || (/^\s*model\.prepare\(b\)\s*(#.*)?$/m.test(source) ? '' : 'Keep <code>model.prepare(b)</code> on the whole batch. The goal is fewer bytes for the CPU to get ready, with every number of the batch still in them.'),
      hints: ['The CPU is the busiest part. How many bytes does it prepare on line 18 for each batch?', 'The data is in <code>np.float64</code>, 8 bytes a number, but the kernel works on <code>np.float32</code>, 4 bytes. Keep the data in 4 bytes a number.']},
    again: {find: /np\.ones\(8 \* n,/, put: 'np.full(8 * n, 2,', wanted: '524288.0', words: 'Output shows the wanted sum for data of ones, but not for other data. The page put 2 in every place, and Output was wrong.'},
    pass: 'The CPU now prepares 128 KB for each batch instead of 256 KB. The run takes 691 µs in the model instead of 891 µs.',
  },
  done: 'You can read how long each part of the machine worked, and find the busiest one.',
};
