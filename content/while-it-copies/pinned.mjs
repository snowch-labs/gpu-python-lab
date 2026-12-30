// SPDX-License-Identifier: MIT
import {keep, timelinePicture} from '../timeline.mjs';
import {RUNS} from './runs.mjs';

const run = RUNS.pinned, [first, second] = run.rows.in;
export default {
  id: 'pinned', title: 'Pinned memory',
  objective: 'See why a copy from the CPU’s ordinary memory takes longer than a copy from pinned memory.',
  topics: ['pinned memory', 'pageable memory'],
  intro: `<p>The CPU’s operating system may move an ordinary array to another place in memory, or out to the disk, at any time. Such memory is called <strong>pageable memory</strong>. NumPy arrays live there.</p>
<p>The GPU cannot copy from memory that may move. So the driver first copies the array into a buffer of its own that stays in place, and the GPU copies from there.</p>
<p>Memory that stays in place is called <strong>pinned memory</strong>, or page-locked memory. Line 19 makes an array there, with <code>cuda.pinned_array</code>.</p>`,
  program: `from numba import cuda
import numpy as np

def us(a, b):
    b.synchronize()
    ms = cuda.event_elapsed_time(
        a, b)
    return round(ms * 1000)

n = 1 << 20
a = cuda.event()
b = cuda.event()
x = np.ones(n, np.float32)
a.record()
d = cuda.to_device(x)
b.record()
print(f'pageable: {us(a, b)} µs')

p = cuda.pinned_array(
    n, np.float32)
p[:] = 1
a.record()
d = cuda.to_device(p)
b.record()
print(f'pinned: {us(a, b)} µs')
`, look: [[13, 25]],
  question: 'Both copies move the same 4 MB over the same link. Which takes longer?',
  choices: {A: 'The copy from pageable memory', B: 'The copy from pinned memory', C: 'Both take the same time'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> The copy from pageable memory moves the bytes twice: first into the driver’s pinned buffer, then over the link.',
    B: '<strong>Not quite: it is A.</strong> Pinned memory is what the GPU copies from. Pageable memory must first be copied into the driver’s pinned buffer.',
    C: '<strong>Not quite: it is A.</strong> The link is the same, but the copy from pageable memory has a step before it: a copy inside the CPU’s memory.',
    '': '<strong>The answer is A.</strong> The copy from pageable memory moves the bytes twice: first into the driver’s pinned buffer, then over the link.',
  },
  timeline: {
    cards: [{picture: 'rows', title: 'The timeline', say: 'The bar in the row of the CPU is its copy into the driver’s buffer. Only the first copy has one.'}],
    shows: ['496 µs in the model'],
  },
  mapIntro: 'Watch both copies on the timeline of the model.',
  map: {timeline: ({until, say}) => timelinePicture(run.rows, {total: run.total, until, label: say})},
  places: [
    {from: 13, to: 15, until: first[0], say: 'Before any byte crosses the link, the CPU copies the 4 MB into the driver’s pinned buffer. In the model the CPU copies 20 GB/s, so that takes 210 µs.'},
    {from: 15, to: 17, until: first[1], say: 'Then the bytes cross the link: 10 µs of fixed cost and 133 µs for 4 MB at 31.5 GB/s. Output shows 353 µs in all.'},
    {from: 19, to: 21, until: first[1], say: 'This array is made in pinned memory. Filling it is ordinary work of the CPU, as for any array.'},
    {from: 22, to: 25, until: second[1], say: 'The GPU copies straight from it. There is no copy inside the CPU’s memory first, so this copy takes 143 µs.'},
  ],
  after: `<h3>Where does the time go?</h3>
<p>A copy from pageable memory pays twice for its bytes: once inside the CPU’s memory, and once over the link. Here the first step takes longer than the second.</p>
<p>There is a second cost. During a copy from pageable memory the CPU is busy, so it cannot get the next piece of work ready. The chapter’s task shows why that matters.</p>
<h3>What removes it</h3>
<p>Keep data that crosses the link often in pinned memory, and fill it there. <code>cuda.pinned_array</code> works like <code>np.empty</code>, and the result is a NumPy array.</p>
<p>Pinned memory cannot be moved, so the operating system has less memory to share out. Pin the buffers that cross the link, not every array.</p>
<h3>On your own machine (optional)</h3>
<p>With an NVIDIA GPU, time this program there. A real driver copies pageable memory in pieces, and sends each piece over the link while it copies the next. So the difference is smaller than the model’s two steps, but it is there. In Nsight Systems, a copy from pageable memory is marked as such.</p>
<p class="takeaway"><strong>Remember:</strong> a copy from pageable memory first copies the bytes inside the CPU’s memory. Copy from pinned memory to skip that step.</p>`,
  tryIt: 'Set the speed of the copy inside the CPU’s memory to 60 GB/s: add <code>from course import model</code> and <code>model.pageable_gbps = 60</code> after line 2. How much does pinned memory save now?',
  fix: {
    goal: 'The program doubles an array and adds 1, four times, copying it to the GPU and back each time. Output should show <code>[31. 31.]</code>. Make it take less than 200 µs in the model. Keep the four copies each way.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def work(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] = a[i] * 2 + 1

n = 1 << 15
x = np.empty(
    n, np.float32)
x[:] = 1
for k in range(4):
    d = cuda.to_device(x)
    work[128, 256](d)
    d.copy_to_host(x)
print(x[:2])
`,
    wanted: '[31. 31.]',
    hints: ['Look at the row of the CPU on the timeline. What is it copying?', 'Make <code>x</code> in pinned memory. It takes the same length and type as here.'],
    solution: [['x = np.empty(', 'x = cuda.pinned_array(']],
    timeline: {cards: [{picture: 'rows'}], most: 200, refuse: keep({in: 4, out: 4, inBytes: {min: 524288}}), hints: ['Each copy still goes through the driver’s buffer first.', 'Make <code>x</code> with <code>cuda.pinned_array</code> in place of <code>np.empty</code>.']},
    again: {find: /x\[:\] = 1/, put: 'x[:] = 2', wanted: '[47. 47.]', words: 'Output shows the wanted numbers for an array of ones, but not for others. The page put 2 in every place, and Output was wrong.'},
    pass: 'The eight copies now start from pinned memory, so none of them is copied inside the CPU’s memory first.',
  },
  done: 'You can tell pageable from pinned memory, and copy from pinned memory.',
};
