// SPDX-License-Identifier: MIT
import {twoWaits} from '../openings.mjs';
import {linePicture, row} from '../cycles.mjs';

// The first warp of each launch, as the model GPU ran it. A run can take a few cycles more or fewer.
const short = row('. F3 I T I M12 I T I T I T I V5 I V7 I V5 I2 V8 I V7 I2 V5 I3 V5 I2 V4 I2 V5 I M478 I2 V7 I V5 T I T I V7 I F I2 E261');
// The compiler puts 8 rounds of the loop together, and this pattern comes back 11 times.
const eight = 'V7 I V7 I V7 I V7 I V7 I V7 I V7 I2 V7 I V5 I F I ';
const long = row(`. F3 I T I M12 I T I T I T I V5 I V7 I V5 I2 V8 I V7 I2 V5 I3 V5 I2 V4 I2 V5 I M457 I2 V7 I V5 T I T F I3 V7 I V5 I T F I3 V7 I V5 I T F I3 V7 I V5 I T I V7 I3 ${eight.repeat(11)}V7 I V7 I V7 I V7 I V7 I V7 I V7 I2 V7 I V5 I3 E262`);
const all = Math.max(short.length, long.length);
export default {
  id: 'what-holds-it-back', title: 'What holds a kernel back',
  objective: 'See from the cycles whether a launch waits most for memory or for its own results.',
  topics: ['bottleneck'],
  intro: `<p>To make a kernel faster, first find out what it waits for. The model GPU on this page counts that in cycles, the ticks of the GPU’s clock. The threads run on an SM, a group of cores, in warps. A warp is 32 threads that run each instruction together. In most cycles a warp waits. Two kinds of waiting depend on what the kernel does:</p>
<ul>
<li><strong>for memory:</strong> numbers that come from the GPU’s memory take long to arrive</li>
<li><strong>for a result:</strong> an instruction, one small step of the kernel, needs what the one before works out</li>
</ul>
${twoWaits}
<p>At the end of a launch, a warp also waits until its last stores have arrived. That takes about the same for both launches here.</p>
<p>The kernel lets savings grow by 1% each year. Line 9 multiplies once for each year. The loop in line 14 starts the kernel twice: first for 1 year, then for 100 years.</p>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def grow(m, rate, years):
    i = cuda.grid(1)
    v = m[i]
    for year in range(years):
        v = v * rate
    m[i] = v

rate = np.float32(1.01)
v = np.full(256, 100, np.float32)
for years in (1, 100):
    m = cuda.to_device(v)
    grow[1, 256](m, rate, years)
    print(m.copy_to_host()[0])
`, look: [[7, 10], [14, 14]],
  question: 'What does a warp wait for most, first for 1 year and then for 100 years?',
  choices: {A: 'memory, memory', B: 'memory, results', C: 'results, results'}, right: 'B',
  why: {
    A: '<strong>Not quite: it is B.</strong> The launch for 100 years reads memory once too. But it multiplies 100 times, one after the other, and each time the warp waits for the result.',
    B: '<strong>Yes, B.</strong> Both launches read memory once. The launch for 100 years also multiplies 100 times, one after the other, and each time the warp waits for the result.',
    C: '<strong>Not quite: it is B.</strong> The launch for 1 year multiplies only once. It waits most for the number that it reads from memory.',
    '': '<strong>The answer is B.</strong> Both launches read memory once. The launch for 100 years also multiplies 100 times, one after the other, and each time the warp waits for the result.',
  },
  cycles: {
    cards: [
      {picture: 'share', launch: 0, title: '1 year', say: 'Memory holds this launch back.'},
      {picture: 'share', launch: 1, title: '100 years', say: 'The multiplications hold this launch back. The wait for memory is about the same.'},
    ],
    shows: [/^8\d\d cycles$/, /^1,[78]\d\d cycles$/],
  },
  mapIntro: 'Watch the first warp of each launch, from its first cycle to its last. A tall line is a cycle in which the warp starts an instruction.',
  map: {cycles: ({steps, here, say}) => linePicture(steps, {here, label: say, total: all})},
  places: [
    {from: 7, to: 7, steps: short, here: [92, 570], say: 'The launch for 1 year. The warp asks for its numbers, and waits about 470 cycles until they come from memory.'},
    {from: 8, to: 9, steps: short, here: [570, 600], say: 'One multiplication takes only a few cycles. A faster multiplication would hardly change this launch.'},
    {from: 7, to: 7, steps: long, here: [92, 549], say: 'The launch for 100 years. The warp waits just as long for its numbers from memory.'},
    {from: 8, to: 9, steps: long, here: [549, 1511], say: 'Then it multiplies 100 times. Each multiplication needs the result of the one before, so the warp waits about 7 cycles each time. Together that is more than the wait for memory.'},
  ],
  after: `<h3>Which change helps?</h3>
<p>Change what the warp waits for most. The two kinds of waiting need different cures:</p>
<ul>
<li>Memory: read fewer numbers, or read them from a nearer place.</li>
<li>Results: put fewer instructions one after the other.</li>
</ul>
<p>A change to the other part gives very little, even when it is a good change. In the launch for 1 year, the multiplication takes only about 10 of the 860 cycles.</p>
<p>What a kernel waits for most is called its <strong>bottleneck</strong>.</p>
<h3>On your own machine (optional)</h3>
<p>On a real GPU, NVIDIA’s profiler Nsight Compute reports, for each kernel, its time and why its warps waited.</p>
<p><a href="https://docs.nvidia.com/nsight-compute/">NVIDIA’s documentation of Nsight Compute</a></p>
<p class="takeaway"><strong>Remember:</strong> look first at what a kernel waits for most, and change that.</p>`,
  tryIt: 'Change 100 in line 14 to 30. What does the second launch wait for most now?',
  fix: {
    goal: 'This program works out what 100 grows to in 100 years, at 1% a year. Output is right, but the warps wait most of all for results: 100 multiplications, one after the other. Every thread multiplies by the same rates. So let Python work out the growth of all 100 years once, in line 12, and let the kernel multiply once. The launch should take fewer than 1,000 cycles.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def grow(m, rate, years):
    i = cuda.grid(1)
    v = m[i]
    for year in range(years):
        v = v * rate
    m[i] = v

rate = np.float32(1.01)
m = np.full(256, 100, np.float32)
m = cuda.to_device(m)
grow[1, 256](m, rate, 100)
r = m.copy_to_host()
print(round(float(r[0]), 1))
`, wanted: '270.5',
    hints: ['Output should show 270.5. In Python, <code>x ** 3</code> is x times x times x. What is the growth of 100 years?', 'Line 12 should hold the growth of all 100 years. Then the loop needs to go round only once.'],
    cycles: {
      most: 1000,
      cards: [{picture: 'share', title: 'The first warp'}],
      hints([{blockCount, warps}, ...more], tries) {
        if (more.length) return `The program has ${more.length + 1} launches. One launch with one multiplication for each thread is enough.`;
        if (blockCount > 16) return `The launch has ${blockCount} small blocks, and each block takes a warp of its own. Keep one block of 256 threads.`;
        if (tries) return 'Line 12 should hold the growth of all 100 years. Then the loop needs to go round only once.';
        const [{value, memory}] = warps;
        return value > memory ? 'The warp still waits most for results. How many times does the loop go round?' : 'The warp still waits longer for results than it has to. How many times does the loop go round?';
      },
    },
    solution: [['rate = np.float32(1.01)', 'rate = np.float32(1.01 ** 100)'], ['grow[1, 256](m, rate, 100)', 'grow[1, 256](m, rate, 1)']],
    again: {find: /np\.full\(256, 100, np\.float32\)/, put: 'np.full(256, 200, np.float32)', wanted: '541.0', words: 'Output shows the wanted text, but not from the numbers in <code>m</code>. The page put 200 in every place, and Output was wrong.'},
    pass: 'Each thread now multiplies its number once, by the growth of all 100 years. What is left is mostly the wait for memory.',
  },
  done: 'You can see what holds a kernel back, and you know which change can help.',
};
