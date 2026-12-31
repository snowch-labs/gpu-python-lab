// SPDX-License-Identifier: MIT
import {keep, time, timelinePicture} from '../timeline.mjs';
import {RUNS} from './runs.mjs';
import {unwaited} from './waits.mjs';

const run = RUNS.wait_every, once = RUNS.wait_once;
export default {
  id: 'wait-once', title: 'Wait once',
  objective: 'Find waits of the CPU that send the pages of a managed array back and forth, and wait only where the CPU needs the data.',
  topics: ['synchronization'],
  intro: `<p>The loop on lines 14 to 16 runs the kernel 3 times on the same managed array. After each kernel, the CPU waits for the GPU.</p>
<p>The CPU does nothing with the array between the kernels. It only prints it at the end.</p>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def work(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] = a[i] * 2 + 1

n = 1 << 16
m = cuda.managed_array(
    n, np.float32)
m[:] = 1
for k in range(3):
    work[256, 256](m)
    cuda.synchronize()
print(m[:3])
`, look: [[14, 16]],
  question: 'How many times do the 4 pages of the array move to the GPU?',
  choices: {A: 'Once, before the first kernel', B: '3 times, once before each kernel', C: 'Never, the array stays in the CPU’s memory'}, right: 'B',
  why: {
    B: '<strong>Yes, B.</strong> In the model each wait sends the pages that the kernel changed back to the CPU. So the next kernel needs them on the GPU again.',
    A: '<strong>Not quite: it is B.</strong> The pages would stay on the GPU between the kernels, but in the model each wait sends them back to the CPU.',
    C: '<strong>Not quite: it is B.</strong> A kernel works on the GPU’s memory. Before each kernel the model moves the pages there.',
    '': '<strong>The answer is B.</strong> In the model each wait sends the pages that the kernel changed back to the CPU. So the next kernel needs them on the GPU again.',
  },
  timeline: {
    cards: [{picture: 'rows', title: 'The timeline', say: 'The pages cross the link 6 times: to the GPU before each kernel, and back after each wait.'}],
    shows: [`${time(run.total)} in the model`],
  },
  mapIntro: 'Watch the pages on the timeline of the model, round by round.',
  map: {timeline: ({until, data = run, say}) => timelinePicture(data.rows, {total: run.total, until, label: say})},
  places: [
    {from: 15, to: 15, until: run.rows.sm[0][1], say: 'The 4 pages move to the GPU, and the first kernel runs for 20 µs.'},
    {from: 16, to: 16, until: run.rows.out[0][1], say: 'The CPU waits for the kernel. The kernel changed every page, so all 4 move back to the CPU.'},
    {from: 14, to: 16, until: run.total, say: `Each round does the same: 4 pages in, a kernel, 4 pages back. The run takes ${time(run.total)} in the model.`},
    {from: 14, to: 17, until: once.total, data: once, say: `With one wait after the loop, on the same scale. The pages move in once and back once, and the run takes ${time(once.total)}.`},
  ],
  after: `<h3>Where does the time go?</h3>
<p>A point where the CPU waits for the GPU is a <strong>synchronization</strong>. In this model each one sends back every page that a kernel changed, because the model cannot see whether the CPU reads it.</p>
<p>Here the CPU does nothing with the array between the kernels. So 4 of the 6 times that the pages cross are not needed.</p>
<h3>What removes it</h3>
<p>Wait only where the CPU uses the array: here once, after the loop, before the print. Kernels in one stream run in order, so each kernel waits for the one before it without the CPU.</p>
<p>Do not drop the last wait. The runtime does not find a CPU that uses a managed array while a kernel may still use it. Output would look right here, and a real GPU could give old values.</p>
<h3>On your own machine (optional)</h3>
<p>On a real GPU a wait moves nothing by itself. Pages move back when the CPU touches the array, such as a print in each round of a loop. In Nsight Systems, look for moves of managed memory next to those lines.</p>
<p><a href="https://docs.nvidia.com/nsight-systems/">NVIDIA’s documentation of Nsight Systems</a></p>
<p class="takeaway"><strong>Remember:</strong> let the CPU wait for the GPU only where it uses the data. In this model every wait sends the changed pages back.</p>`,
  tryIt: 'Make the loop 6 rounds, <code>range(6)</code> on line 14. How much longer does the run take, and how many times do the pages cross?',
  fix: {
    goal: 'The loop adds <code>b</code> to <code>a</code> 5 times, and Output should show <code>[11. 11. 11.]</code>. Make the run take less than 300 µs in the model, with the same 5 kernels and both arrays in managed memory.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def step(a, b):
    i = cuda.grid(1)
    if i < a.size:
        a[i] += b[i]

n = 1 << 15
a = cuda.managed_array(
    n, np.float32)
b = cuda.managed_array(
    n, np.float32)
a[:] = 1
b[:] = 2
for k in range(5):
    step[128, 256](a, b)
    cuda.synchronize()
print(a[:3])
`,
    wanted: '[11. 11. 11.]',
    hints: ['How many times should the kernel run before the print?', 'Keep the 5 kernels in the loop, and the print after it.'],
    refuse: unwaited,
    solution: [['    cuda.synchronize()', 'cuda.synchronize()']],
    timeline: {cards: [{picture: 'rows'}], most: 300, refuse: keep({kernel: 5, pagesIn: {min: 4}}), hints: ['Look at the timeline. How often do the pages of <code>a</code> cross the link?', 'Each wait sends the pages of <code>a</code> back to the CPU. The CPU needs <code>a</code> only for the print.']},
    again: {find: /b\[:\] = 2/, put: 'b[:] = 3', wanted: '[16. 16. 16.]', words: 'Output shows the wanted numbers for these values of <code>b</code>, but not for others. The page put 3 in every place of <code>b</code>, and Output was wrong.'},
    pass: 'The pages of <code>a</code> move to the GPU once and back once. The pages of <code>b</code> never move back, because no kernel changes them. The run takes 233 µs in the model, against 586 µs.',
  },
  done: 'You can find waits that move pages back and forth, and let the CPU wait only where it uses the data.',
};
