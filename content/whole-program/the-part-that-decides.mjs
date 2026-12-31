// SPDX-License-Identifier: MIT
import {keep, varyPicture} from '../timeline.mjs';

// The totals of the run, from model.vary: the time of one kernel in µs, and the time of the whole run in the model.
const VALUES = [[0, 531.4], [10, 611.4], [20, 691.4], [30, 771.4], [40, 851.4]].map(([value, totalUs]) => ({value, totalUs}));
const chart = (upto, say) => varyPicture({name: 'kernel_us', set: 20, values: VALUES.slice(0, upto)}, {label: say, unit: 'µs'});
export default {
  id: 'the-part-that-decides', title: 'Speed up the part that decides',
  objective: 'Change the time of one part in the model, and see how much of the whole run it can save.',
  topics: ['Amdahl’s law'],
  intro: `<p>The program of the lesson before takes 691 µs in the model. Its 8 kernels take 20 µs each.</p>
<p>Lines 11 and 12 ask the model for the time of the whole run again, for kernels of 0, 10, 20, 30 and 40 µs. A chart below Output shows them. The program runs once, and its Output stays the same.</p>`,
  program: `from numba import cuda
import numpy as np
from course import model

@cuda.jit
def scale(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] = a[i] * 0.5 + 1

model.vary('kernel_us', 0, 40,
           steps=5)
n = 1 << 15
h = np.ones(n, np.float32)
d = cuda.device_array_like(h)
for k in range(8):
    model.prepare(h)
    d.copy_to_device(h)
    scale[128, 256](d)
    d.copy_to_host(h)
print(h[:2])
`, look: [[11, 12], [16, 20]],
  question: 'Suppose a kernel took no time at all. How much shorter would the run be?',
  choices: {A: 'About a quarter shorter', B: 'About half as long', C: 'Almost no time would be left'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> The kernels take 160 µs of the 691. Without them the run still takes 531 µs in the model.',
    B: '<strong>Not quite: it is A.</strong> The kernels take only 160 µs of the 691. Without them the run still takes 531 µs in the model.',
    C: '<strong>Not quite: it is A.</strong> The CPU’s work and the copies stay. Without the kernels the run still takes 531 µs in the model.',
    '': '<strong>The answer is A.</strong> The kernels take 160 µs of the 691. Without them the run still takes 531 µs in the model.',
  },
  timeline: {
    cards: [{picture: 'vary', title: 'The whole run, for each kernel time', unit: 'µs', say: 'The ring is the run as it is, with kernels of 20 µs. Even at 0 µs the run takes 531 µs.'}],
    shows: ['5 values'],
  },
  mapIntro: 'Watch the chart fill, one kernel time at a time. A dot is the time of the whole run in the model.',
  map: {timeline: ({upto, say}) => chart(upto, say)},
  places: [
    {from: 11, to: 12, upto: 1, say: 'The first dot is the run with kernels that take no time: 531 µs. That is the time of everything that is not a kernel.'},
    {from: 16, to: 20, upto: 3, say: 'Each 10 µs of a kernel adds 80 µs, because the loop launches 8 kernels. The ring is the run as it is: 691 µs.'},
    {from: 11, to: 12, upto: 5, say: 'With kernels of 40 µs the run takes 851 µs. The line rises and falls with the kernel, but it never goes below 531 µs.'},
  ],
  after: `<h3>Where does the time go?</h3>
<p>The kernels take 160 µs of the 691. A kernel twice as fast saves 80 µs, and a kernel that takes no time saves 160 µs, about a quarter of the run.</p>
<p>This is <strong>Amdahl’s law</strong>: making one part faster shortens the whole run at most by that part’s share of it. The other parts stay as they are.</p>
<h3>What removes it</h3>
<p>Change the part with the largest share first. Here the CPU’s work alone takes 200 µs, more than all the kernels. Taking it away would save more than a kernel that takes no time.</p>
<h3>On your own machine (optional)</h3>
<p>Before you make a kernel faster, look at its share of the run in Nsight Systems. A kernel that takes a tenth of the run can save at most a tenth of it.</p>
<p><a href="https://docs.nvidia.com/nsight-systems/">NVIDIA’s documentation of Nsight Systems</a></p>
<p class="takeaway"><strong>Remember:</strong> a part can save at most its share of the run. Speed up the part with the largest share first.</p>`,
  tryIt: 'Ask for the CPU’s work instead: <code>model.vary(\'cpu_us_per_mb\', 0, 400, steps=5)</code> on lines 11 and 12. How low does the line go?',
  fix: {
    goal: 'The program feeds 8 batches to the kernel, and Output should show <code>393216.0</code>. It takes 2.09 ms in the model. Make it take less than 1 ms, with the same 8 batches, kernels and copies, and <code>model.prepare</code> of each batch. Find the part with the largest share first.',
    program: `from numba import cuda
import numpy as np
from course import model

@cuda.jit
def scale(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] = a[i] * 0.5 + 1

n = 1 << 15
data = np.ones(8 * n, np.float32)
d = cuda.device_array(
    n, np.float32)
total = 0.0
for k in range(8):
    b = data[k * n:(k + 1) * n]
    model.prepare(data)
    d.copy_to_device(b)
    scale[128, 256](d)
    total += d.copy_to_host().sum()
print(total)
`,
    wanted: '393216.0',
    hints: ['Does every batch go through the kernel, and is its sum added to <code>total</code>?', 'Each batch <code>b</code> should be prepared, copied, scaled and added once.'],
    solution: [['model.prepare(data)', 'model.prepare(b)']],
    timeline: {cards: [{picture: 'engines'}, {picture: 'rows'}], most: 1000, refuse: keep({cpu: 8, cpuBytes: {min: 1048576}, kernel: 8, in: 8}),
      hints: ['The CPU works for most of the run. How many bytes does it prepare in each step, on line 18?', 'Each step prepares all of <code>data</code>, 1 MB, though it copies only its batch <code>b</code>.']},
    again: {find: /np\.ones\(8 \* n,/, put: 'np.full(8 * n, 2,', wanted: '524288.0', words: 'Output shows the wanted sum for data of ones, but not for other data. The page put 2 in every place, and Output was wrong.'},
    pass: 'Each step now prepares only its own batch of 128 KB. The run takes 691 µs in the model instead of 2.09 ms, and a faster kernel would not have come near.',
  },
  done: 'You can see how much one part can save, and speed up the part with the largest share first.',
};
