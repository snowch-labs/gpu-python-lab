// SPDX-License-Identifier: MIT
import {pathPicture} from '../data-path.mjs';
import {keep, timelinePicture} from '../timeline.mjs';
import {RUNS} from './runs.mjs';

const run = RUNS.through_the_cpu, [read] = run.rows.disk, [, staged] = run.rows.cpu;
export default {
  id: 'through-the-cpu', title: 'From a disk, through the CPU',
  objective: 'Follow a file from the disk to the GPU, and see what part of the time the read through the CPU takes.',
  topics: ['page cache', 'read size'],
  intro: `<p>Data often starts on a disk. A program opens the file, reads its bytes into the CPU’s memory, makes an array of them, and copies the array to the GPU.</p>
<figure class="intro-picture">${pathPicture('The path of a file: from the disk into the CPU’s memory, then over the link into the GPU’s memory.', {disk: true})}
<figcaption>Without help, every byte from the disk goes through the CPU’s memory.</figcaption></figure>
<p>The runtime has a simulated disk, <code>/disk</code>, and the model times each read from it. In the model the disk reads 7 GB/s, what fast drives are sold as, and each read has a fixed cost of 100 µs.</p>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def scale(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] *= 2

n = 1 << 15
x = np.ones(n, np.float32)
x.tofile('/disk/day.bin')
f = open('/disk/day.bin', 'rb')
data = f.read()
x = np.frombuffer(data,
                  np.float32)
d = cuda.to_device(x)
scale[128, 256](d)
print(d[:3].copy_to_host())
`, look: [[13, 17]],
  question: 'The file is 128 KB, and the run takes 176 µs in the model. What part of that is the read from the disk?',
  choices: {A: 'About two thirds', B: 'About a tenth', C: 'Almost none'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> The read takes 119 µs: 100 µs of fixed cost, and 19 µs for 128 KB at 7 GB/s. The CPU’s copies, the link and the kernel share the rest.',
    B: '<strong>Not quite: it is A.</strong> The read takes 119 µs of the 176. Its fixed cost of 100 µs alone is more than half.',
    C: '<strong>Not quite: it is A.</strong> A disk is far slower than memory. The read takes 119 µs of the 176.',
    '': '<strong>The answer is A.</strong> The read takes 119 µs: 100 µs of fixed cost, and 19 µs for 128 KB at 7 GB/s.',
  },
  timeline: {
    cards: [{picture: 'rows', title: 'The timeline', say: 'The row of the disk comes first. The short bars of the CPU are its copies of the bytes.'}],
    shows: ['176 µs in the model'],
  },
  mapIntro: 'Follow the file on the timeline of the model.',
  map: {timeline: ({until, say}) => timelinePicture(run.rows, {total: run.total, until, label: say})},
  places: [
    {from: 11, to: 12, until: 0, say: 'The program writes 128 KB of ones to a file on the simulated disk. The model does not time the writing, only what comes after it.'},
    {from: 13, to: 14, until: read[1], say: 'The read takes 119 µs in the model: 100 µs of fixed cost, then 19 µs for the bytes.'},
    {from: 14, to: 16, until: run.rows.cpu[0][1], say: 'The CPU copies the bytes out of the file’s buffer into data, 7 µs. NumPy then makes an array of those bytes without copying them.'},
    {from: 17, to: 17, until: run.rows.in[0][1], say: `The copy to the GPU starts with a third copy of the bytes, into the driver’s buffer, until ${Math.round(staged[1])} µs. Then they cross the link.`},
    {from: 18, to: 19, until: run.total, say: 'The kernel takes 20 µs, and three numbers come back. The SMs waited 146 µs for the file.'},
  ],
  after: `<h3>Where does the time go?</h3>
<p>A file that goes to the GPU through the CPU is copied in the CPU’s memory before it crosses the link: out of the file’s buffer, which the operating system calls the <strong>page cache</strong>, and into the driver’s buffer. The read from the disk comes first and takes the longest.</p>
<p>In the model, each read pays the fixed cost of the disk. So the <strong>read size</strong> matters as much as for a copy: a file read in many small parts pays it many times.</p>
<p>A real system softens this. Python and the operating system read ahead, so many small reads in a row seldom each wait for the disk. Reads that jump around the file still do.</p>
<h3>What removes it</h3>
<ul>
<li>Read a file in large parts, or whole.</li>
<li>Read once what several kernels need, and keep it on the GPU.</li>
<li>Skip the CPU, as the next lesson shows.</li>
</ul>
<h3>On your own machine (optional)</h3>
<p>Time <code>f.read()</code> on a large file of your own. Read it twice: the second time the operating system usually has it in memory already, so it is much faster. A fair measure of a disk starts with the file not in memory.</p>
<p class="takeaway"><strong>Remember:</strong> a file on its way to the GPU through the CPU is read, copied twice in the CPU’s memory, then copied over the link. Read it in large parts.</p>`,
  tryIt: 'Make the file 8 times larger, <code>n = 1 &lt;&lt; 18</code> on line 10, and 1024 blocks on line 18. Which part of the run grows the most?',
  fix: {
    goal: 'The program reads the file 4 KB at a time. Output should show <code>[2. 2. 2.]</code>. Make the run take less than 300 µs in the model, with the same file.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def scale(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] *= 2

n = 1 << 13
x = np.ones(n, np.float32)
x.tofile('/disk/day.bin')
f = open('/disk/day.bin', 'rb')
data = b''
while len(data) < 4 * n:
    data += f.read(1 << 12)
x = np.frombuffer(data,
                  np.float32)
d = cuda.to_device(x)
scale[32, 256](d)
print(d[:3].copy_to_host())
`,
    wanted: '[2. 2. 2.]',
    hints: ['Look at the row of the disk. How many reads are there, and what does each pay first?', 'Without a size, <code>f.read()</code> reads the rest of the file in one read.'],
    solution: [['while len(data) < 4 * n:\n    data += f.read(1 << 12)', 'data += f.read()\nassert len(data) == 4 * n']],
    timeline: {cards: [{picture: 'rows'}], most: 300, refuse: keep({readBytes: {min: 32768}}), hints: ['Each read still pays the fixed cost of 100 µs.', 'Read the whole file with one <code>f.read()</code>.']},
    again: {find: /np\.ones\(n, np\.float32\)/, put: 'np.full(n, 3, np.float32)', wanted: '[6. 6. 6.]', words: 'Output shows the wanted numbers for a file of ones, but not for others. The page wrote 3 in every place, and Output was wrong.'},
    pass: 'One read pays the fixed cost of the disk once instead of 8 times. The run takes about 150 µs in the model instead of 850 µs.',
  },
  done: 'You can follow a file through the CPU to the GPU, and read it in large parts.',
};
