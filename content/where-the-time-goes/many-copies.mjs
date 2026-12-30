// SPDX-License-Identifier: MIT
import {keep, timelinePicture} from '../timeline.mjs';
import {pathPicture} from '../data-path.mjs';
import {RUNS} from './runs.mjs';

const run = RUNS.many_copies, ONE = 1034;
export default {
  id: 'many-copies', title: 'Many copies or one',
  objective: 'Find out why 100 small copies take longer than one large copy of the same bytes.',
  topics: ['copy overhead'],
  intro: `<p>Before a kernel can use an array, the array travels from the CPU’s memory to the GPU’s memory, over the link between them. A result travels back the same way.</p>
<p>This part times programs in a model of a machine: copies, kernels and reads, from a few stated numbers. It is not the model GPU of the chapters “Inside the GPU” and “Comparing two programs fairly”, which counts the cycles of each instruction. Here a kernel takes a fixed 20 µs, whatever it does.</p>
<p>In this model a copy over the link costs two things. Starting it takes a fixed time, whatever its size. Then each byte takes time, as fast as the link carries it. And from an ordinary NumPy array, the CPU first copies the bytes once itself. The chapter “Copy while the GPU works” shows why.</p>
<ul>
<li>Lines 14 to 17 copy 100 arrays of 4 KB, one by one.</li>
<li>Lines 20 to 23 join them into one array of 400 KB, and copy that once.</li>
</ul>
<p>The program times both parts with <strong>events</strong>, marks that the GPU reaches when the work before them is done. Here the times come from the model, not from a GPU.</p>
<figure class="intro-picture">${pathPicture('The path of an array: from the CPU’s memory, over the link, into the GPU’s memory, where a kernel uses it. A result goes back the same way.')}
<figcaption>Every copy crosses the link between the two memories.</figcaption></figure>`,
  program: `from numba import cuda
import numpy as np

def us(a, b):
    b.synchronize()
    ms = cuda.event_elapsed_time(
        a, b)
    return round(ms * 1000)

a = cuda.event()
b = cuda.event()
parts = [np.ones(1024, np.float32)
         for k in range(100)]
a.record()
for p in parts:
    cuda.to_device(p)
b.record()
print(f'100 copies: {us(a, b)} µs')

whole = np.concatenate(parts)
a.record()
cuda.to_device(whole)
b.record()
print(f'one copy: {us(a, b)} µs')
`, look: [[14, 24]],
  question: 'Both parts copy the same 400 KB to the GPU. What does Output show?',
  choices: {A: 'About the same time for both', B: 'The 100 copies take far longer', C: 'The one copy takes longer'}, right: 'B',
  why: {
    B: '<strong>Yes, B.</strong> The bytes are the same, so they take the same time on the link. But the 100 copies pay the fixed cost 100 times, and the one copy pays it once.',
    A: '<strong>Not quite: it is B.</strong> The bytes take the same time, but each copy also has a fixed cost. The 100 copies pay it 100 times.',
    C: '<strong>Not quite: it is B.</strong> One large copy does not wait longer for its bytes than 100 small ones. It pays the fixed cost once, and they pay it 100 times.',
    '': '<strong>The answer is B.</strong> The bytes are the same, so they take the same time on the link. But the 100 copies pay the fixed cost 100 times, and the one copy pays it once.',
  },
  timeline: {
    cards: [{picture: 'rows', title: 'The timeline', say: 'The row of copies to the GPU is full of thin bars. The copy of the whole array is the last bar on the right.'}],
    shows: ['1.08 ms in the model'],
  },
  mapIntro: 'Watch the timeline of the model fill as the program runs. A bar is a copy, from its start to its end.',
  map: {timeline: ({until, say}) => timelinePicture(run.rows, {total: run.total, until, label: say})},
  places: [
    {from: 14, to: 16, until: 11, say: 'The first copy starts. For 10 µs no byte moves: that is the fixed cost of a copy in this model. Then its 4 KB cross the link in a fraction of a microsecond.'},
    {from: 15, to: 17, until: ONE, say: 'The next copy starts when this one is done, and pays the fixed cost again. 100 copies take about 1,000 µs, almost all of it fixed cost.'},
    {from: 20, to: 23, until: run.total, say: 'The whole 400 KB in one copy pays the fixed cost once. Its bytes take 13 µs on the link, and the CPU’s own work on them 20 µs more.'},
    {from: 24, to: 24, until: run.total, say: 'Output shows the two times: about 1,030 µs and 43 µs, for the same bytes.'},
  ],
  after: `<h3>Where does the time go?</h3>
<p>The time of a copy that does not depend on its size is called the <strong>copy overhead</strong>. Here the model takes 10 µs, a number chosen for teaching. On a real machine it is usually smaller: step 4 shows how to time it there.</p>
<p>So count the copies as well as the bytes. Many small copies can cost more than the bytes they move.</p>
<h3>What removes it</h3>
<p>Join small arrays into one on the CPU, and copy that once. The bytes still cross the link, but they cross together, and the fixed cost is paid once.</p>
<h3>On your own machine (optional)</h3>
<p>You need a computer with an NVIDIA GPU for this part. Time the two parts of this program there, with the same events. Run them once first, so that the start of the GPU is not counted. Each <code>cuda.to_device</code> also makes room in the GPU’s memory, so the difference divided by 99 is that and the copy overhead together.</p>
<p class="takeaway"><strong>Remember:</strong> each copy has a fixed cost. Join many small copies into one.</p>`,
  tryIt: 'Make the parts larger: <code>np.ones(65536, np.float32)</code> on line 12. Now the bytes count more than the fixed cost. How close are the two times?',
  fix: {
    goal: 'The program adds up 100 arrays of 256 ones on the GPU, and should show <code>25600</code>. It copies each array and starts a kernel for each. Make it take less than 1 ms in the model, with one copy of the arrays to the GPU, besides the one of <code>out</code>, and one launch.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def add(a, out):
    i = cuda.grid(1)
    if i < a.size:
        v = a[i]
        cuda.atomic.add(out, 0, v)

parts = [np.ones(256, np.int32)
         for k in range(100)]
out = cuda.to_device(
    np.zeros(1, np.int32))
for p in parts:
    d = cuda.to_device(p)
    add[1, 256](d, out)
print(out.copy_to_host()[0])
`,
    wanted: '25600',
    hints: ['NumPy can join the 100 arrays into one array on the CPU. Copy that one.', 'One array of 25,600 numbers needs 100 blocks of 256 threads.'],
    solution: [['for p in parts:\n    d = cuda.to_device(p)\n    add[1, 256](d, out)', 'whole = np.concatenate(parts)\nd = cuda.to_device(whole)\nadd[100, 256](d, out)']],
    timeline: {cards: [{picture: 'rows'}], most: 1000, refuse: keep({in: 2, inBytes: {min: 102400}, kernel: 1}), hints: ['Each copy and each launch has a fixed cost. Join the arrays first.', 'Join the arrays with <code>np.concatenate</code>, copy the result once, and start one launch for all of it.']},
    again: {find: /np\.ones\(256, np\.int32\)/, put: 'np.full(256, 2, np.int32)', wanted: '51200', words: 'Output shows 25600 for arrays of ones, but not the sum of other arrays. The page put 2 in every place, and Output was wrong.'},
    pass: 'One copy and one launch do the work of 100 of each, in about 60 µs of the model instead of 3 ms.',
  },
  done: 'You can see the fixed cost of each copy, and join many small copies into one.',
};
