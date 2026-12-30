// SPDX-License-Identifier: MIT
import {rowsAndColumns} from '../openings.mjs';
import {barsPicture} from '../cycles.mjs';

const kernels = `@cuda.jit
def rows(a, out):
    i = cuda.grid(1)
    s = 0
    for k in range(8):
        s += a[i, k]
    out[i] = s

@cuda.jit
def cols(b, out):
    i = cuda.grid(1)
    s = 0
    for k in range(8):
        s += b[k, i]
    out[i] = s
`;
export default {
  id: 'the-size-of-the-job', title: 'The size of the real job',
  objective: 'Compare two versions with few threads and with many.',
  intro: `<p>Each sensor has 32 readings, and a thread adds up the first 8 readings of its sensor. Two kernels do the same work, each on its own form of the data:</p>
<ul>
<li><code>rows</code> reads the array <code>a</code>, with one row for each sensor.</li>
<li><code>cols</code> reads the array <code>b</code>, with one column for each sensor.</li>
</ul>
${rowsAndColumns}
<p>The page runs both with 32 sensors and with 1,024, one thread for each sensor. The threads run in warps, groups of 32 that run each instruction together. The page counts the cycles of the model GPU, the ticks of its clock.</p>
<p>With 32 sensors, <code>rows</code> takes about 1,300 cycles, and <code>cols</code> takes about 3,800.</p>`,
  program: `from numba import cuda
import numpy as np

${kernels}
for n in (32, 1024):
    a = np.ones((n, 32), np.int32)
    b = np.ones((32, n), np.int32)
    a = cuda.to_device(a)
    b = cuda.to_device(b)
    x = np.zeros(n, np.int32)
    out = cuda.to_device(x)
    rows[1, n](a, out)
    cols[1, n](b, out)
    print(out.copy_to_host().sum())
`, look: [[9, 9], [17, 17], [20, 20]],
  question: 'Which kernel takes fewer cycles with 1,024 sensors?',
  choices: {A: 'rows, by far', B: 'rows, by a little', C: 'cols'}, right: 'C',
  why: {
    A: '<strong>Not quite: it is C.</strong> <code>rows</code> makes 8 times as many requests for its numbers. With 32 threads that does not matter much. With 1,024 threads the requests queue up, and <code>cols</code> takes half the cycles.',
    B: '<strong>Not quite: it is C.</strong> <code>rows</code> makes 8 times as many requests for its numbers. With 32 threads that does not matter much. With 1,024 threads the requests queue up, and <code>cols</code> takes half the cycles.',
    C: '<strong>Yes, C.</strong> <code>rows</code> makes 8 times as many requests for its numbers. With 32 threads that does not matter much. With 1,024 threads the requests queue up, and <code>cols</code> takes half the cycles.',
    '': '<strong>The answer is C.</strong> <code>rows</code> makes 8 times as many requests for its numbers. With 32 threads that does not matter much. With 1,024 threads the requests queue up, and <code>cols</code> takes half the cycles.',
  },
  cycles: {
    cards: [
      {picture: 'bars', launches: [0, 1], title: '32 sensors', say: '<code>rows</code> is ahead.'},
      {picture: 'bars', launches: [2, 3], title: '1,024 sensors', say: 'The same two kernels, and <code>cols</code> is ahead.'},
    ],
    shows: [],
  },
  mapIntro: 'Watch what holds each kernel back, first with 32 threads and then with 1,024.',
  map: {cycles: ({bars, unit, say}) => barsPicture(bars, {unit, label: say})},
  places: [
    {from: 9, to: 9, bars: [['rows, 32 threads', 1316], ['cols, 32 threads', 3790]], say: 'The 8 readings of a sensor stand side by side in <code>a</code>. The first read brings all 8 into a cache, a small store near the cores. The other 7 reads find them there. So the warp waits long only once.'},
    {from: 17, to: 17, bars: [['rows, 32 threads', 1316], ['cols, 32 threads', 3790]], say: 'In <code>b</code> each of the 8 readings stands in another row. So the warp waits long 8 times, once in each round. With one warp nothing fills this time.'},
    {from: 9, to: 9, bars: [['rows, 1,024 threads', 8192], ['cols, 1,024 threads', 1024]], unit: 'requests', say: 'A request brings one piece of 32 bytes, from a cache or from memory. In <code>a</code> each thread of a warp needs another row, so one read of a warp makes 32 requests. In <code>b</code> the threads read neighbours, and that takes 4 requests. With 1,024 threads this adds up.'},
    {from: 27, to: 28, bars: [['rows, 1,024 threads', 8683], ['cols, 1,024 threads', 4302]], say: 'The block runs on one SM, a group of cores. In this model GPU an SM can take one request in a cycle. So <code>rows</code> needs at least 8,192 cycles. <code>cols</code> still waits 8 times, but now 32 warps wait at the same time.'},
  ],
  after: `<h3>Why did the winner change?</h3>
<p>With few threads, the length of each wait decides. With many threads, other warps work while one waits, and then the number of requests decides. So the small test and the real job are held back by different things.</p>
<p>A small test is good for finding mistakes. To choose between two versions, use as many numbers and threads as the real job has.</p>
<h3>On your own machine (optional)</h3>
<p>On a real GPU, NVIDIA’s profiler Nsight Compute reports, for each kernel, its time and why its warps waited.</p>
<p><a href="https://docs.nvidia.com/nsight-compute/">NVIDIA’s documentation of Nsight Compute</a></p>
<p class="takeaway"><strong>Remember:</strong> compare two versions at the size of the real job. Another size can have another winner.</p>`,
  tryIt: 'Change 1024 in line 20 to 256. Which kernel is ahead with 256 sensors?',
  fix: {
    goal: 'This job has only 64 sensors. A test with 1,024 sensors had chosen <code>cols</code>, but that is not the size of this job. Change line 26 so that the program uses the kernel that is better for 64 sensors. The launch should take fewer than 2,000 cycles.',
    program: `from numba import cuda
import numpy as np

${kernels}
a = np.ones((64, 32), np.int32)
b = np.ones((32, 64), np.int32)
a = cuda.to_device(a)
b = cuda.to_device(b)
x = np.zeros(64, np.int32)
out = cuda.to_device(x)
cols[1, 64](b, out)
print(out.copy_to_host().sum())
`, wanted: '512',
    hints: ['Output should show 512: 64 sensors with 8 readings of 1. Which array does each kernel read?', 'The kernel that was better with 32 sensors reads the array <code>a</code>.'],
    cycles: {
      most: 2000,
      cards: [{picture: 'share', title: 'The first warp'}],
      hints: ['64 sensors are 2 warps. Is that closer to the test with 32 sensors, or to the one with 1,024?', 'The kernel that was better with 32 sensors reads the array <code>a</code>.'],
    },
    solution: [['cols[1, 64](b, out)', 'rows[1, 64](a, out)']],
    again: {find: /np\.ones\(\(64, 32\), np\.int32\)/, put: 'np.ones((64, 32), np.int32) * 3', wanted: '1536', words: 'Output shows the wanted text, but not from the readings. The page put 3 in every place, and Output was wrong.'},
    pass: 'With 2 warps the length of each wait decides, so <code>rows</code> is the better one here. It takes about a third of the cycles.',
  },
  done: 'You know why a comparison needs the size of the real job.',
};
