// SPDX-License-Identifier: MIT
import {time, timelinePicture} from '../timeline.mjs';
import {RUNS} from './runs.mjs';

const run = RUNS.missing_wait, fixed = RUNS.missing_wait_waited;
export default {
  id: 'missing-wait', title: 'A missing wait',
  objective: 'Find work in two streams that uses the same array with nothing to order it, and make one stream wait for the other.',
  topics: ['event', 'missing wait'],
  intro: `<p>Work in one stream runs in order. Work in two streams has no order at all, unless the program gives it one.</p>
<p>Here line 16 copies an array to the GPU in stream <code>s</code>. Line 17 runs a kernel on it in stream <code>t</code>, and line 18 copies it back in <code>t</code>.</p>
<p>The simulated GPU runs one thing at a time, so Output looks right. But the runtime also checks the order of the work, as a real GPU would run it.</p>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def work(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] = a[i] * 2 + 1

n = 1 << 15
h = cuda.pinned_array(
    n, np.float32)
h[:] = 1
s = cuda.stream()
t = cuda.stream()
d = cuda.to_device(h, stream=s)
work[128, 256, t](d)
d.copy_to_host(h, stream=t)
t.synchronize()
print(h[:2])
`, look: [[14, 19]],
  question: 'Output shows [3. 3.], the right numbers. Is the program right?',
  choices: {A: 'Yes, Output is right', B: 'No, the kernel may start before its data is on the GPU', C: 'No, the copy back may start before the kernel is done'}, right: 'B',
  why: {
    B: '<strong>Yes, B.</strong> The copy is in stream <code>s</code> and the kernel in stream <code>t</code>, and nothing makes <code>t</code> wait for <code>s</code>.',
    A: '<strong>Not quite: it is B.</strong> Output is right here because the simulated GPU runs one thing at a time. A real GPU may start the kernel before the copy is done.',
    C: '<strong>Not quite: it is B.</strong> The kernel and the copy back are both in stream <code>t</code>, so they run in order. The copy in is in another stream.',
    '': '<strong>The answer is B.</strong> The copy is in stream <code>s</code> and the kernel in stream <code>t</code>, and nothing makes <code>t</code> wait for <code>s</code>.',
  },
  timeline: {
    cards: [{picture: 'rows', title: 'The timeline', say: 'In the model the kernel starts at once, while its data is still crossing the link.'}],
    shows: [`${time(run.total)} in the model`],
  },
  mapIntro: 'Watch the copy and the kernel on the timeline of the model, as a real GPU might run them.',
  map: {timeline: ({until, data = run, say}) => timelinePicture(data.rows, {total: fixed.total, until, label: say})},
  places: [
    {from: 16, to: 16, until: run.rows.in[0][1], say: 'The copy of the array starts in stream s. It takes 14 µs to cross.'},
    {from: 17, to: 17, until: run.rows.in[0][1], say: 'The kernel goes into stream t, which has nothing before it. So it starts at once, and reads the array while the copy is still writing it.'},
    {from: 18, to: 20, until: run.total, say: 'Output shows the right numbers only because the simulated GPU ran the copy first. The runtime reports a missing wait for lines 16 and 17.'},
    {from: 16, to: 19, until: fixed.total, data: fixed, say: `With an event between the streams, the kernel waits for the copy. The run takes ${time(fixed.total)}, and its result is certain.`},
  ],
  after: `<h3>What went wrong?</h3>
<p>Two streams that use the same array with no order between them are a <strong>missing wait</strong>. The result may change from run to run, and a test on one machine may never show it.</p>
<p>That is why the runtime checks every pair of uses of an array, and stops with an error when nothing orders them.</p>
<h3>What removes it</h3>
<p>An <strong>event</strong> is a mark in a stream. Record it after the copy, with <code>e.record(s)</code>. Then <code>e.wait(t)</code> makes stream <code>t</code> wait until the GPU reaches the mark. The CPU does not wait.</p>
<p>Putting both in the same stream works too. Use an event when the two must be in different streams, for example to overlap with other work.</p>
<h3>On your own machine (optional)</h3>
<p>A real GPU gives no error for a missing wait: it gives a wrong result, sometimes. NVIDIA’s Compute Sanitizer has a tool, racecheck, for races on shared memory inside a kernel. For the order of streams, the safest check is to read the program as this lesson does.</p>
<p><a href="https://docs.nvidia.com/compute-sanitizer/">NVIDIA’s documentation of Compute Sanitizer</a></p>
<p class="takeaway"><strong>Remember:</strong> work in two streams has no order. When one stream needs what another made, record an event in the first, and make the second wait for it.</p>`,
  tryIt: 'Put the kernel in stream <code>s</code>: <code>work[128, 256, s](d)</code> on line 17. Which missing wait does the runtime still report?',
  fix: {
    goal: 'The kernel runs in stream <code>t</code> on an array that stream <code>s</code> copies, and the runtime reports a missing wait. Keep both streams. Make <code>t</code> wait for the copy, so that the run has no missing wait and Output shows <code>[3. 3.]</code>.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def work(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] = a[i] * 2 + 1

n = 1 << 13
h = cuda.pinned_array(
    n, np.float32)
h[:] = 1
s = cuda.stream()
t = cuda.stream()
e = cuda.event()
d = cuda.to_device(h, stream=s)
# Record an event in s, and
# make t wait for it.
work[32, 256, t](d)
d.copy_to_host(h, stream=t)
t.synchronize()
print(h[:2])
`,
    wanted: '[3. 3.]',
    hints: ['The event <code>e</code> is made on line 16, but not used yet.', 'Record <code>e</code> in stream <code>s</code> after the copy, then make stream <code>t</code> wait for <code>e</code>.'],
    solution: [['# Record an event in s, and\n# make t wait for it.', 'e.record(s)\ne.wait(t)']],
    timeline: {cards: [{picture: 'rows'}]},
    again: {find: /h\[:\] = 1/, put: 'h[:] = 2', wanted: '[5. 5.]', words: 'Output shows the wanted numbers for an array of ones, but not for others. The page put 2 in every place, and Output was wrong.'},
    pass: 'The kernel now waits for the event, and the event for the copy. The two streams are in order where they share the array, and nowhere else.',
  },
  done: 'You can find a missing wait between two streams, and order them with an event.',
};
