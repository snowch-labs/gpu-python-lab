// SPDX-License-Identifier: MIT
import {keep, time, timelinePicture} from '../timeline.mjs';
import {RUNS} from './runs.mjs';

const run = RUNS.two_streams, both = RUNS.two_streams_fixed;
const piece = run.rows.sm[0], next = run.rows.in[1];
export default {
  id: 'two-streams', title: 'Two streams',
  objective: 'Let the copies of one piece of data overlap with the work on another, with two streams.',
  topics: ['stream', 'overlap'],
  intro: `<p>A GPU can copy and compute at the same time. The link and the SMs are different parts of the machine, and in the model each has a row of its own.</p>
<p>The program cuts an array of 512 KB into four pieces of 128 KB. For each piece it copies the piece to the GPU, runs the kernel on it, and copies it back.</p>
<p>The array <code>h</code> is in pinned memory, so the CPU never copies it first.</p>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def work(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] = a[i] * 2 + 1

n = 1 << 15
h = cuda.pinned_array(
    4 * n, np.float32)
h[:] = 1
d = cuda.device_array(
    4 * n, np.float32)
for k in range(4):
    g = d[k * n:(k + 1) * n]
    c = h[k * n:(k + 1) * n]
    g.copy_to_device(c)
    work[128, 256](g)
    g.copy_to_host(c)
print(h.sum())
`, look: [[16, 21]],
  question: 'While the SMs work on piece 0, what does the link do?',
  choices: {A: 'Nothing: piece 1 waits for its turn', B: 'It copies piece 1 to the GPU', C: 'It copies piece 0 back'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> All the work is in one queue, so each copy and each kernel waits until the one before it is done.',
    B: '<strong>Not quite: it is A.</strong> The link could copy piece 1, but the copy waits in the same queue as the kernel, until the kernel is done.',
    C: '<strong>Not quite: it is A.</strong> Piece 0 can only go back when the kernel is done with it. And piece 1 waits in the same queue.',
    '': '<strong>The answer is A.</strong> All the work is in one queue, so each copy and each kernel waits until the one before it is done.',
  },
  timeline: {
    cards: [{picture: 'rows', title: 'The timeline', say: 'Only one row has a bar at any time. Each part of the machine waits while another works.'}],
    shows: [`${time(run.total)} in the model`],
  },
  mapIntro: 'Watch the first pieces, then the same work in two streams.',
  map: {timeline: ({until, data = run, say}) => timelinePicture(data.rows, {total: run.total, until, label: say})},
  places: [
    {from: 19, to: 20, until: piece[1], say: 'Piece 0 crosses to the GPU, and the kernel works on it. The link has nothing to do meanwhile.'},
    {from: 21, to: 21, until: next[0], say: 'Piece 0 goes back. Only then does piece 1 start to cross.'},
    {from: 16, to: 21, until: run.total, say: `The four pieces take ${time(run.total)}, one step after the other.`},
    {from: 16, to: 21, until: run.total, data: both, say: `The same work in two streams, on the same scale. A piece crosses while the SMs work on the one before, and it all takes ${time(both.total)}.`},
  ],
  after: `<h3>Where does the time go?</h3>
<p>Without a stream of its own, all work goes into one queue, the default stream. Each copy and each kernel waits for the one before it, even when they use different data.</p>
<p>A <strong>stream</strong> is a queue of copies and kernels of its own. Work in one stream runs in order. Work in two streams can run at the same time, which is called <strong>overlap</strong>.</p>
<h3>What removes it</h3>
<ul>
<li>Make two streams with <code>cuda.stream()</code>.</li>
<li>Put the copies and the kernel of each piece in one stream, with <code>stream=s</code> and a third number in the launch: <code>work[128, 256, s](g)</code>.</li>
<li>Give the pieces the two streams in turn, and wait for both with <code>cuda.synchronize()</code> before the CPU reads the results.</li>
</ul>
<p>An asynchronous copy only overlaps when its CPU array is in pinned memory. From pageable memory the CPU waits for it.</p>
<h3>On your own machine (optional)</h3>
<p>With an NVIDIA GPU, look at a program like this in Nsight Systems. With two streams, the bars of copies and kernels stand on top of each other on its timeline.</p>
<p class="takeaway"><strong>Remember:</strong> work in one stream waits in line. Put independent pieces in two streams, so that a copy and a kernel can overlap.</p>`,
  tryIt: 'Make the kernel slower: add <code>from course import model</code> and <code>model.kernel_us = 60</code> after line 2. Which row of the timeline is full now?',
  fix: {
    goal: 'The program has two streams, <code>ss</code>, and gives each piece one of them, <code>s</code>. But no copy and no kernel goes into <code>s</code>. Put them there, so that the run takes less than 150 µs in the model. Output should show <code>393216.0</code>.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def work(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] = a[i] * 2 + 1

n = 1 << 15
h = cuda.pinned_array(
    4 * n, np.float32)
h[:] = 1
d = cuda.device_array(
    4 * n, np.float32)
ss = [cuda.stream(), cuda.stream()]
for k in range(4):
    s = ss[k % 2]
    g = d[k * n:(k + 1) * n]
    c = h[k * n:(k + 1) * n]
    g.copy_to_device(c)
    work[128, 256](g)
    g.copy_to_host(c)
cuda.synchronize()
print(h.sum())
`,
    wanted: '393216.0',
    hints: ['The copies and the kernel need the stream <code>s</code>. Both copies take it as <code>stream=s</code>.', 'A launch takes a stream as a third number between the brackets.'],
    solution: [['    g.copy_to_device(c)\n    work[128, 256](g)\n    g.copy_to_host(c)', '    g.copy_to_device(c, stream=s)\n    work[128, 256, s](g)\n    g.copy_to_host(c, stream=s)']],
    timeline: {cards: [{picture: 'rows'}], most: 150, refuse: keep({in: 4, out: 4, kernel: 4}), hints: ['Some work is still in the default stream, so it waits for everything before it.', 'Give the stream to both copies with <code>stream=s</code>, and to the launch as a third number.']},
    again: {find: /h\[:\] = 1/, put: 'h[:] = 2', wanted: '655360.0', words: 'Output shows the wanted number for an array of ones, but not for others. The page put 2 in every place, and Output was wrong.'},
    pass: 'Each piece now runs in its own stream, so a copy of one piece overlaps with the kernel of another.',
  },
  done: 'You can put copies and kernels in streams, and make them overlap.',
};
