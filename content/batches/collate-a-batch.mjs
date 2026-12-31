// SPDX-License-Identifier: MIT
import {keep, timelinePicture} from '../timeline.mjs';
import {RUNS} from './runs.mjs';

const run = RUNS.gather, copies = run.rows.in, gathered = run.rows.cpu.at(-1);
export default {
  id: 'collate-a-batch', title: 'Collate a batch',
  objective: 'Collate the samples of a batch into one pinned array on the CPU, and copy them with one copy.',
  topics: ['collate'],
  intro: `<p>A neural network sees its samples in a shuffled order, so that each batch is a mix. The chapter “Where does the time go?” joined pieces in their own order. The samples of a shuffled batch lie apart. Here <code>x</code> holds 64 samples of 4 KB, one in each row, and <code>pick</code> holds the 16 rows of the next batch.</p>
<p>Lines 19 and 20 copy the batch to the GPU one sample at a time. Lines 27 to 29 first put the 16 rows side by side in a pinned array <code>h</code>, and copy that once.</p>
<p><code>model.prepare(h)</code> on line 28 stands for the CPU’s work of putting the rows together. In the model it takes 200 µs for each MB.</p>`,
  program: `from numba import cuda
import numpy as np
from course import model

def us(a, b):
    b.synchronize()
    ms = cuda.event_elapsed_time(
        a, b)
    return round(ms * 1000)

x = np.ones((64, 1024), np.float32)
order = np.arange(64) * 37 % 64
pick = order[:16]
d = cuda.device_array(
    (16, 1024), np.float32)
a = cuda.event()
b = cuda.event()
a.record()
for j, k in enumerate(pick):
    d[j].copy_to_device(x[k])
b.record()
print(f'16 copies: {us(a, b)} µs')

h = cuda.pinned_array(
    (16, 1024), np.float32)
a.record()
h[:] = x[pick]
model.prepare(h)
d.copy_to_device(h)
b.record()
print(f'one copy: {us(a, b)} µs')
`, look: [[19, 20], [27, 29]],
  question: 'Both ways put the same 64 KB on the GPU. How do the 16 copies compare with collating first and copying once, in the model?',
  choices: {A: 'The 16 copies take about 7 times longer', B: 'They take the same time, as the bytes are the same', C: 'The one copy takes longer, because the CPU collates first'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> The 16 copies take 165 µs, and collating with one copy takes 25 µs. Each copy pays its fixed cost, for only 4 KB.',
    B: '<strong>Not quite: it is A.</strong> The bytes are the same, but each of the 16 copies pays a fixed cost of 10 µs. They take 165 µs, against 25 µs.',
    C: '<strong>Not quite: it is A.</strong> The CPU’s work on 64 KB takes about 12 µs in the model. 16 fixed costs of 10 µs take far longer.',
    '': '<strong>The answer is A.</strong> The 16 copies take 165 µs, and collating with one copy takes 25 µs. Each copy pays its fixed cost, for only 4 KB.',
  },
  timeline: {
    cards: [{picture: 'rows', title: 'The timeline', say: 'The 16 bars at the start are the copies of single samples. The CPU’s bar and one wide copy at the end are the collated batch.'}],
    shows: ['190 µs in the model'],
  },
  mapIntro: 'Watch both ways on the timeline of the model, on one scale.',
  map: {timeline: ({until, say}) => timelinePicture(run.rows, {total: run.total, until, label: say})},
  places: [
    {from: 20, to: 20, until: copies[0][1], say: 'The first sample crosses alone. Its copy pays 10 µs to start, for only 4 KB.'},
    {from: 19, to: 22, until: copies[15][1], say: 'One copy for each sample of the batch, in the shuffled order: 16 copies in 165 µs. Almost all of it is the fixed cost of each copy.'},
    {from: 27, to: 28, until: gathered[1], say: 'The CPU puts the 16 rows side by side in <code>h</code>. In the model that work takes 12.5 µs.'},
    {from: 29, to: 31, until: run.total, say: 'One copy of 64 KB from pinned memory takes 12 µs. The batch is on the GPU after 25 µs, in place of 165.'},
  ],
  after: `<h3>Where does the time go?</h3>
<p>The samples of a shuffled batch lie apart in the CPU’s memory. One copy for each sample pays the fixed cost of a copy for every sample, however small.</p>
<p>To put the samples of a batch side by side in one array is to <strong>collate</strong> the batch. It costs the CPU some work, but the batch then needs only one copy.</p>
<h3>What removes it</h3>
<ul>
<li>Collate each batch on the CPU, and copy it once.</li>
<li>Collate into pinned memory, so that the copy does not need a copy of its own on the CPU first.</li>
<li>Make the pinned array once, and fill it again for every batch.</li>
</ul>
<h3>On your own machine (optional)</h3>
<p>The data loaders of machine-learning libraries collate each batch in this way, and many can put it in pinned memory. On the timeline of NVIDIA’s Nsight Systems, a batch that crosses as many small copies looks like the start of this one.</p>
<p><a href="https://docs.nvidia.com/nsight-systems/">NVIDIA’s documentation of Nsight Systems</a></p>
<p class="takeaway"><strong>Remember:</strong> collate the samples of a batch on the CPU first. Then the batch crosses the link in one copy.</p>`,
  tryIt: 'Give a copy a smaller fixed cost, <code>model.copy_cost_us = 2</code> on a new line after line 3. How far apart are the two ways now?',
  fix: {
    goal: 'The program copies a batch of 32 samples of 256 tokens to the GPU one sample at a time, and adds up its tokens. Output should show <code>[24320]</code>. Make the run take less than 100 µs in the model: keep the loop over <code>pick</code>, but let it put each picked row into its place in the pinned array <code>h</code>. Then get <code>h</code> ready with <code>model.prepare(h)</code>, and copy it once.',
    program: `from numba import cuda
import numpy as np
from course import model

@cuda.jit
def total(t, s):
    r = cuda.blockIdx.x
    c = cuda.threadIdx.x
    cuda.atomic.add(s, 0, t[r, c])

L = 256
x = np.arange(128 * L,
              dtype=np.int32)
x = (x // L % 7).reshape(128, L)
pick = np.arange(128) * 5 % 128
pick = pick[:32]
d = cuda.device_array(
    (32, L), np.int32)
h = cuda.pinned_array(
    (32, L), np.int32)
out = cuda.to_device(
    np.zeros(1, np.int32))
for j, k in enumerate(pick):
    d[j].copy_to_device(x[k])
# Collate into h, get it
# ready, and copy it once.
total[32, L](d, out)
print(out.copy_to_host())
`,
    wanted: '[24320]',
    hints: ['Which samples does <code>d</code> hold when the kernel starts?', 'Put each picked row of <code>x</code> into <code>h</code>, and copy all of <code>h</code> to <code>d</code> before the kernel.'],
    solution: [['    d[j].copy_to_device(x[k])\n# Collate into h, get it\n# ready, and copy it once.', '    h[j] = x[k]\nmodel.prepare(h)\nd.copy_to_device(h)']],
    timeline: {cards: [{picture: 'rows'}], most: 100, refuse: (source, reply) => keep({in: 2, kernel: 1, cpuBytes: {min: 32768}})(source, reply)
      // The goal keeps the loop over pick: each row goes into its place in h there.
      || (/x\[pick\]/.test(source.replace(/#.*$/gm, '')) ? 'The goal keeps the loop over <code>pick</code>. Put each picked row into its place in <code>h</code> there, one row at a time.' : '')
      || ((reply?.timeline?.ops ?? []).some(op => op.kind === 'copy' && op.direction === 'in' && op.bytes >= 4096 && !op.pinned) ? 'The batch still crosses from pageable memory. Collate it into the pinned array <code>h</code>, and copy <code>h</code> to the GPU.' : ''), hints: ['How many copies cross the link, and what does each one pay before its bytes?', 'In the loop, put row <code>k</code> of <code>x</code> into row <code>j</code> of <code>h</code>. After the loop, one copy of <code>h</code> to <code>d</code>.']},
    again: {find: /L % 7/, put: 'L % 5', wanted: '[3072]', words: 'Output shows the wanted total for these tokens, but not for others. The page made the tokens 0 to 4 in place of 0 to 6, and Output was wrong.'},
    pass: 'The batch crosses the link in one copy of 32 KB, after the CPU collates it row by row. The run takes 57 µs in the model in place of 363 µs.',
  },
  done: 'You can collate the samples of a batch on the CPU, and copy the batch to the GPU in one copy.',
};
