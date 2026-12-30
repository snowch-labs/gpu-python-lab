// SPDX-License-Identifier: MIT
import {pathPicture} from '../data-path.mjs';
import {keep, varyPicture} from '../timeline.mjs';

// The totals of the run, from model.vary: the speed of the disk in GB/s, and the time of the whole run.
const VALUES = [[1, 261.1], [3, 173.7], [5, 156.2], [7, 148.7], [9, 144.6], [11, 141.9], [13, 140.1], [15, 138.7]].map(([value, totalUs]) => ({value, totalUs}));
const chart = (upto, say) => varyPicture({name: 'disk_gbps', set: 7, values: VALUES.slice(0, upto)}, {label: say, unit: 'GB/s'});
export default {
  id: 'direct-path', title: 'The direct path',
  objective: 'Read a file straight into the GPU’s memory, and see what the speed of the disk changes then.',
  topics: ['direct path', 'disk speed'],
  intro: `<p>Some machines can move a file from the disk into the GPU’s memory without a stop in the CPU’s memory. This is called the <strong>direct path</strong>.</p>
<figure class="intro-picture">${pathPicture('The two paths of a file: through the CPU’s memory and over the link, or along the direct path from the disk into the GPU’s memory.', {disk: true, direct: true})}
<figcaption>The dashed line is the direct path. It needs support in the disk, the system and the driver.</figcaption></figure>
<p>The model has one: line 12 turns it on, and <code>read_into_gpu</code> on line 20 reads a file into a GPU array. Line 13 asks for the run again at 8 speeds of the disk.</p>`,
  program: `from numba import cuda
import numpy as np
from course import model
from course import read_into_gpu

@cuda.jit
def scale(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] *= 2

model.direct_path = True
model.vary('disk_gbps', 1, 15,
           steps=8)
n = 1 << 15
x = np.ones(n, np.float32)
x.tofile('/disk/day.bin')
d = cuda.device_array(
    n, np.float32)
read_into_gpu('/disk/day.bin', d)
scale[128, 256](d)
print(d[:3].copy_to_host())
`, look: [[12, 20]],
  question: 'The same file took 176 µs through the CPU. With the direct path the run takes 149 µs. What happens when the disk gets twice as fast, from 7 to 15 GB/s?',
  choices: {A: 'The run takes less than a tenth less', B: 'The run takes half as long', C: 'The run takes a third less'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> 149 µs becomes 139 µs. The fixed cost of 100 µs for each read does not change with the speed of the disk.',
    B: '<strong>Not quite: it is A.</strong> Only the bytes get faster, 19 µs becomes 9 µs. The fixed cost of 100 µs stays.',
    C: '<strong>Not quite: it is A.</strong> 149 µs becomes 139 µs. Most of a read of 128 KB is the fixed cost of 100 µs, which stays.',
    '': '<strong>The answer is A.</strong> 149 µs becomes 139 µs. The fixed cost of 100 µs for each read does not change with the speed of the disk.',
  },
  timeline: {
    cards: [{picture: 'vary', title: 'The whole run, for each speed of the disk', unit: 'GB/s', say: 'The ring is the run at 7 GB/s. Above 5 GB/s the line is almost flat.'}],
    shows: ['8 values'],
  },
  mapIntro: 'Watch the chart fill, one speed of the disk at a time. A dot is the time of the whole run in the model.',
  map: {timeline: ({upto, say}) => chart(upto, say)},
  places: [
    {from: 18, to: 20, upto: 1, say: 'The program makes an array on the GPU and reads the file straight into it. No copy in the CPU’s memory, and no separate copy over the link.'},
    {from: 13, to: 14, upto: 1, say: 'At 1 GB/s the run takes 261 µs: the bytes take 131 µs of it.'},
    {from: 13, to: 14, upto: 4, say: 'At 7 GB/s, the speed of this run, it takes 149 µs. That is 27 µs less than through the CPU.'},
    {from: 13, to: 14, upto: 8, say: 'At 15 GB/s it takes 139 µs. The fixed cost of each read, 100 µs, is now most of the run.'},
  ],
  after: `<h3>Where does the time go?</h3>
<p>The direct path removes the copies in the CPU’s memory and the separate copy over the link. What is left is the read itself.</p>
<p>A faster disk only shortens the part of a read that grows with its bytes. The <strong>disk speed</strong> matters for large reads. For small ones the fixed cost decides.</p>
<h3>What removes it</h3>
<ul>
<li>Read straight into the GPU’s memory, where the machine supports it.</li>
<li>Read in large parts, so that the fixed cost is paid seldom.</li>
<li>Spread the data over several disks, which a direct path can read at the same time.</li>
</ul>
<h3>On your own machine (optional)</h3>
<p>NVIDIA calls its direct path GPUDirect Storage. It needs a supported disk, file system and driver. From Python, one way to use it is the RAPIDS library KvikIO. On a machine without that support, KvikIO still reads the file, through the CPU.</p>
<p><a href="https://docs.nvidia.com/gpudirect-storage/">NVIDIA’s documentation of GPUDirect Storage</a></p>
<p class="takeaway"><strong>Remember:</strong> the direct path skips the CPU’s memory. Then the disk decides: its speed for large reads, and its fixed cost for small ones.</p>`,
  tryIt: 'Vary the fixed cost of the disk instead: <code>model.vary(\'disk_latency_us\', 0, 140, steps=8)</code> on lines 13 and 14. Which number matters more for this file?',
  fix: {
    goal: 'The program reads a file through the CPU and copies it to the GPU. Output should show <code>[2. 2. 2.]</code>. Make the run take less than 160 µs in the model, with the same file.',
    program: `from numba import cuda
import numpy as np
from course import model
from course import read_into_gpu

@cuda.jit
def scale(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] *= 2

n = 1 << 15
name = '/disk/day.bin'
x = np.ones(n, np.float32)
x.tofile(name)
f = open(name, 'rb')
x = np.frombuffer(f.read(),
                  np.float32)
d = cuda.to_device(x)
scale[128, 256](d)
print(d[:3].copy_to_host())
`,
    wanted: '[2. 2. 2.]',
    hints: ['Lines 3 and 4 bring in what the direct path needs. Nothing uses them yet.', 'Turn on <code>model.direct_path</code>, make <code>d</code> with <code>cuda.device_array</code>, and read the file into it with <code>read_into_gpu</code>.'],
    solution: [["f = open(name, 'rb')\nx = np.frombuffer(f.read(),\n                  np.float32)\nd = cuda.to_device(x)", 'model.direct_path = True\nd = cuda.device_array(\n    n, np.float32)\nread_into_gpu(name, d)']],
    timeline: {cards: [{picture: 'rows'}], most: 160, refuse: keep({readBytes: {min: 131072}, kernel: 1}), hints: ['The bytes still go through the CPU’s memory.', 'Read the file with <code>read_into_gpu(name, d)</code>, with <code>model.direct_path = True</code> before it.']},
    again: {find: /np\.ones\(n, np\.float32\)/, put: 'np.full(n, 3, np.float32)', wanted: '[6. 6. 6.]', words: 'Output shows the wanted numbers for a file of ones, but not for others. The page wrote 3 in every place, and Output was wrong.'},
    pass: 'The file goes straight from the disk into the GPU’s memory. The run takes 149 µs in the model instead of 176 µs.',
  },
  done: 'You can read a file along the direct path of the model, and tell when the disk’s speed or its fixed cost decides the time.',
};
