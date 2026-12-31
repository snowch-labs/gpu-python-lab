// SPDX-License-Identifier: MIT
import {keep, time, timelinePicture} from '../timeline.mjs';

// Step 3 draws the learner's run (src/map.mjs). In the CPU's row each copy has a bar: the first two are
// the CPU's work on the copy to the GPU and on the copy back of the first round.
const round = run => run.rows.cpu[1][1], second = run => run.rows.cpu[3][1];
const LOOP = 'for k in range(8):\n    d = cuda.to_device(x)\n    step[128, 256](d)\n    x = d.copy_to_host()';
export default {
  id: 'copy-once', title: 'Copy once, run many times',
  objective: 'Keep data on the GPU between kernels, and see what part of the time the kernel takes.',
  topics: ['data reuse'],
  intro: `<p>A program runs a kernel 8 times on an array of 128 KB. Each run adds 1 to every number.</p>
<p>Line 12 copies the array to the GPU in each round of the loop, and line 14 copies it back. So the array crosses the link 16 times.</p>
<p>In the model, a kernel takes 20 µs, a number chosen for teaching. The link carries 31.5 GB/s, what PCI Express 4.0 with 16 lanes is built for.</p>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def step(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] += 1

x = np.zeros(1 << 15, np.float32)
for k in range(8):
    d = cuda.to_device(x)
    step[128, 256](d)
    x = d.copy_to_host()
print(x[:3])
`, look: [[11, 14]],
  question: 'The whole run takes 491 µs in the model. What part of it do the SMs spend on the kernel?',
  choices: {A: 'About a third', B: 'Almost all of it', C: 'About a tenth'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> 8 kernels of 20 µs are 160 µs. The rest goes to the 16 copies, and to the CPU’s own work on them.',
    B: '<strong>Not quite: it is A.</strong> 8 kernels of 20 µs are only 160 µs. Most of the time goes to the 16 copies.',
    C: '<strong>Not quite: it is A.</strong> 8 kernels of 20 µs are 160 µs of the 491, more than a tenth. The 16 copies take most of the rest.',
    '': '<strong>The answer is A.</strong> 8 kernels of 20 µs are 160 µs. The rest goes to the 16 copies, and to the CPU’s own work on them.',
  },
  timeline: {
    cards: [
      {picture: 'rows', title: 'The timeline', say: 'The thin bars of the SMs are the kernels. The copies to the GPU and back fill most of the time.'},
      {picture: 'waited', title: 'What the SMs did', say: 'The SMs work for 160 µs, and wait for the rest.'},
    ],
    shows: ['491 µs in the model', '491 µs in the model'],
  },
  mapIntro: 'Watch the first two rounds of the loop on the timeline of the model.',
  // The same work with one copy each way, a changed copy of the program that runs after the learner's run.
  map: {live: true, compare: {kept: {change: [[LOOP, 'd = cuda.to_device(x)\nfor k in range(8):\n    step[128, 256](d)\nx = d.copy_to_host()']], about: 'with one copy to the GPU before the loop and one back after it'}},
    timeline: ({until, data, say}, run) => {
      const shown = data ? run.compare[data] : run;
      return shown ? timelinePicture(shown.rows, {total: run.total, until: until(run), label: say}) : '<p class="map-wait">The page could not run the changed copy of the program. Run the program in step 2 again.</p>';
    }},
  places: [
    {from: 12, to: 12, until: run => run.rows.in[0][1], say: 'The CPU copies the array into a buffer of the driver. Then the array crosses the link to the GPU.',
      ran: ({rows: {cpu, in: copies}}) => `In your run the CPU’s copy took ${time(cpu[0][1] - cpu[0][0])}, and the crossing ${time(copies[0][1] - copies[0][0])}.`},
    {from: 13, to: 13, until: run => run.rows.sm[0][1], say: 'In the model a kernel runs for 20 µs. Only now do the SMs have work.'},
    {from: 14, to: 14, until: round, say: 'The array crosses back, and the CPU copies it out of the driver’s buffer. The first round of the loop is done.',
      ran: run => `In your run it took ${time(round(run))}.`},
    {from: 11, to: 14, until: second, say: 'The second round does the same again: the same 128 KB to the GPU, a kernel, the same 128 KB back.'},
    {from: 11, to: 14, until: run => run.total, data: 'kept', say: 'Here is the same work with one copy to the GPU before the loop, and one back after it, on the same scale. The page runs this changed copy of the program after yours: <code>d = cuda.to_device(x)</code> moves above line 11, and <code>x = d.copy_to_host()</code> below the loop.',
      ran: ({compare: {kept}}) => kept ? `It takes ${time(kept.total)}, and the 8 kernels of 20 µs take most of it.` : ''},
  ],
  after: `<h3>Where does the time go?</h3>
<p>The array does not change between rounds on the CPU. So every copy after the first one moves bytes that the GPU already had.</p>
<p>Keeping data on the GPU between kernels is called <strong>data reuse</strong>. Copy in once, run all the kernels, and copy back once.</p>
<h3>What removes it</h3>
<ul>
<li>Join many small copies into one.</li>
<li>Keep data on the GPU between kernels.</li>
<li>Make arrays for results on the GPU with <code>cuda.device_array</code>, so that they never cross the link on the way in.</li>
</ul>
<h3>On your own machine (optional)</h3>
<p>NVIDIA’s profiler, Nsight Systems, can record a Python program, for example with <code>nsys profile python my_program.py</code>. Its timeline has rows for copies and kernels, like the one here. A pattern of copy, kernel, copy, repeated, is this lesson’s pattern.</p>
<p><a href="https://docs.nvidia.com/nsight-systems/">NVIDIA’s documentation of Nsight Systems</a></p>
<p class="takeaway"><strong>Remember:</strong> do not copy data back and forth between kernels. Leave it on the GPU until the CPU needs it.</p>`,
  tryIt: 'Make the array larger, <code>np.zeros(1 &lt;&lt; 17, np.float32)</code> on line 10, and 512 blocks on line 13. What part of the time does the kernel take now?',
  fix: {
    goal: 'The kernel <code>step</code> runs 12 times on an array, and Output should show <code>[12. 12. 12.]</code>. Make the run take less than 350 µs in the model, with the same 12 kernels and the array still copied to the GPU.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def step(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] += 1

x = np.zeros(1 << 13, np.float32)
for k in range(12):
    d = cuda.to_device(x)
    step[32, 256](d)
    x = d.copy_to_host()
print(x[:3])
`,
    wanted: '[12. 12. 12.]',
    hints: ['The CPU does nothing with <code>x</code> between the kernels. Which copies are needed?', 'One copy before the loop and one after it are enough. The kernels can all work on the same GPU array.'],
    solution: [['for k in range(12):\n    d = cuda.to_device(x)\n    step[32, 256](d)\n    x = d.copy_to_host()', 'd = cuda.to_device(x)\nfor k in range(12):\n    step[32, 256](d)\nx = d.copy_to_host()']],
    timeline: {cards: [{picture: 'rows'}], most: 350, refuse: keep({kernel: 12, inBytes: {min: 32768}}), hints: ['The array still crosses the link in each round.', 'Move the copy to the GPU before the loop, and the copy back after it.']},
    again: {find: /range\(12\)/, put: 'range(7)', wanted: '[7. 7. 7.]', words: 'Output shows 12 for 12 rounds, but not the right number for others. The page made it 7 rounds, and Output was wrong.'},
    pass: 'The array crosses the link twice instead of 24 times. The 12 kernels now take most of the time, 240 µs of 265 in the model.',
  },
  done: 'You can keep data on the GPU between kernels, and see when the kernel, not the copies, decides the time.',
};
