// SPDX-License-Identifier: MIT
import {timelinePicture} from '../timeline.mjs';
import {RUNS} from './runs.mjs';

const run = RUNS.timed;
export default {
  id: 'time-one-part', title: 'Time each part with events',
  objective: 'Put events around each part of a step, and add up the time of each part over the whole run.',
  topics: ['instrumentation'],
  intro: `<p>The profile of a whole run says which part of the machine is busy. It does not say which lines of the program the time belongs to.</p>
<p>The program of the lesson before now has an event before and after each part of a step: the CPU’s work, the copy to the GPU, the kernel and the copy back. The function <code>us</code> on line 11 gives the time between two events, in µs of the model.</p>
<p>Line 34 adds up the time of each part over the 8 steps, and line 35 prints the four sums.</p>`,
  program: `from numba import cuda
import numpy as np
from course import model

@cuda.jit
def scale(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] = a[i] * 0.5 + 1

def us(a, b):
    ms = cuda.event_elapsed_time(
        a, b)
    return ms * 1000

n = 1 << 15
h = np.ones(n, np.float32)
d = cuda.device_array_like(h)
e = [cuda.event()
     for p in range(5)]
t = [0.0, 0.0, 0.0, 0.0]
for k in range(8):
    e[0].record()
    model.prepare(h)
    e[1].record()
    d.copy_to_device(h)
    e[2].record()
    scale[128, 256](d)
    e[3].record()
    d.copy_to_host(h)
    e[4].record()
    e[4].synchronize()
    for p in range(4):
        t[p] += us(e[p], e[p + 1])
print([round(x) for x in t])
`, look: [[22, 35]],
  question: 'Output shows the four sums: the CPU’s work, the copy to the GPU, the kernel and the copy back. Which one is largest?',
  choices: {A: 'The CPU’s work, model.prepare', B: 'The copy to the GPU', C: 'The kernel'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> Output shows <code>[200, 166, 160, 166]</code>. The CPU’s work takes 25 µs in each of the 8 steps.',
    B: '<strong>Not quite: it is A.</strong> Output shows <code>[200, 166, 160, 166]</code>. Each copy takes about 21 µs, and the CPU’s work 25 µs.',
    C: '<strong>Not quite: it is A.</strong> Output shows <code>[200, 166, 160, 166]</code>. The kernel takes 20 µs, and the CPU’s work 25 µs.',
    '': '<strong>The answer is A.</strong> Output shows <code>[200, 166, 160, 166]</code>. The CPU’s work takes 25 µs in each of the 8 steps.',
  },
  timeline: {
    cards: [{picture: 'rows', title: 'The timeline', say: 'Each pair of events stands around one bar, or around a copy and the CPU’s own copy beside it.'}],
    shows: ['691 µs in the model'],
  },
  mapIntro: 'Watch the first step on the timeline of the model, one pair of events at a time.',
  map: {timeline: ({until, say}) => timelinePicture(run.rows, {total: run.rows.cpu[2][1], until, label: say})},
  places: [
    {from: 23, to: 25, until: run.rows.cpu[0][1], say: 'The first two events stand around the CPU’s work. The second one is recorded when the CPU has done it, after 25 µs.'},
    {from: 25, to: 27, until: run.rows.in[0][1], say: 'The next pair stands around the copy to the GPU. It holds the CPU’s own copy into the driver’s buffer and the copy over the link: 21 µs.'},
    {from: 27, to: 29, until: run.rows.sm[0][1], say: 'The kernel takes 20 µs between its two events.'},
    {from: 29, to: 32, until: run.rows.cpu[2][1], say: 'The copy back and the CPU’s copy out of the driver’s buffer take 21 µs. The CPU waits for the last event before it adds up.'},
    {from: 33, to: 35, until: run.rows.cpu[2][1], say: 'After 8 steps the sums are 200, 166, 160 and 166 µs. Together they are about the whole run, 691 µs in the model.'},
  ],
  after: `<h3>Where does the time go?</h3>
<p>Events say which part of the program the time belongs to. Marking the parts of a program to time them is called <strong>instrumentation</strong>.</p>
<p>Here the CPU’s work is the largest part, 200 µs. The copies to the GPU take 166 µs in all, and so do the copies back. 52 µs of each is the CPU copying into or out of the driver’s buffer.</p>
<p>The four sums add up to the run only because nothing overlaps. With streams, two parts can run at the same time, and the sums add up to more than the run.</p>
<h3>What removes it</h3>
<p>Events remove nothing. They show where to look. Start with the largest sum: here the CPU’s work, and then the CPU’s copies of pageable memory.</p>
<h3>On your own machine (optional)</h3>
<p>Events give times on a real GPU too, and you can add them up the same way. Nsight Systems can also show named ranges of the program beside its copies and kernels, so that you need not add up events yourself.</p>
<p><a href="https://docs.nvidia.com/nsight-systems/">NVIDIA’s documentation of Nsight Systems</a></p>
<p class="takeaway"><strong>Remember:</strong> time each part of a step with events, and add the times up over the run. The largest sum is where to start.</p>`,
  tryIt: 'Make <code>h</code> pinned memory on line 17: <code>h = cuda.pinned_array(n, np.float32)</code>, and then <code>h[:] = 1</code>. Which sums change?',
  fix: {
    goal: 'Another program times the five parts of each step: the CPU’s work, the copy to the GPU, two kernels and the copy back. <code>h</code> is pinned here. Output should show the sum of each part over all 6 steps, <code>[75, 72, 120, 120, 72]</code>, but it shows the times of one step only.',
    program: `from numba import cuda
import numpy as np
from course import model

@cuda.jit
def scale(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] = a[i] * 0.5 + 1

@cuda.jit
def shift(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] -= 1

def us(a, b):
    ms = cuda.event_elapsed_time(
        a, b)
    return ms * 1000

n = 1 << 14
h = cuda.pinned_array(
    n, np.float32)
h[:] = 1
d = cuda.device_array_like(h)
e = [cuda.event()
     for p in range(6)]
t = [0.0] * 5
for k in range(6):
    e[0].record()
    model.prepare(h)
    e[1].record()
    d.copy_to_device(h)
    e[2].record()
    scale[64, 256](d)
    e[3].record()
    shift[64, 256](d)
    e[4].record()
    d.copy_to_host(h)
    e[5].record()
    e[5].synchronize()
    for p in range(5):
        t[p] = us(e[p], e[p + 1])
print([round(x) for x in t])
`,
    wanted: '[75, 72, 120, 120, 72]',
    hints: ['What does line 44 keep of the time of the steps before?', 'Each sum should grow by the time of its part in every step, not be set again.'],
    solution: [['        t[p] = us(e[p], e[p + 1])', '        t[p] += us(e[p], e[p + 1])']],
    timeline: {cards: [{picture: 'rows'}]},
    again: {find: /for k in range\(6\)/, put: 'for k in range(4)', wanted: '[50, 48, 80, 80, 48]', words: 'Output shows the wanted numbers for 6 steps, but not for others. The page made it 4 steps, and Output was wrong.'},
    pass: 'Each sum now adds up its part over the 6 steps. In the model the CPU’s work takes 75 µs, each kernel 120 µs and each copy 72 µs. With an ordinary NumPy array <code>h</code> each copy would take 92 µs, because the CPU first copies the bytes once itself.',
  },
  done: 'You can time each part of a step with events, and add the times up over the whole run.',
};
