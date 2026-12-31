// SPDX-License-Identifier: MIT
import {keep} from '../timeline.mjs';
import {sizesPicture} from './pictures.mjs';

// The time of all 65,536 samples for each size of a batch, as the example prints it.
const SIZES = [[1024, 1929], [4096, 492], [16384, 144], [65536, 101]];
export default {
  id: 'batch-size', title: 'The size of a batch',
  objective: 'Time the same data in batches of four sizes, and see which costs a bigger batch spreads over more samples.',
  topics: ['batch size'],
  intro: `<p>A neural network does not take its data one sample at a time. It takes a batch: some samples that the CPU gets ready, copies to the GPU and gives to one launch together.</p>
<p>How many samples go into one batch is the <strong>batch size</strong>. Here the same 65,536 numbers go through the loop of lines 26 to 30 four times, with four batch sizes.</p>
<p>Line 25 and line 31 put events around each round, as in the chapter “Where does the time go?”. Output shows the time of all 65,536 samples for each size.</p>
<p>That chapter showed that each copy has a fixed cost. A batch pays it too, and the cost of a launch as well. What is new here is the part of the time that no batch size takes away.</p>`,
  program: `from numba import cuda
import numpy as np
from course import model

@cuda.jit
def scale(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] = a[i] * 0.5

def us(a, b):
    b.synchronize()
    ms = cuda.event_elapsed_time(
        a, b)
    return round(ms * 1000)

N = 1 << 16
x = np.ones(N, np.float32)
a = cuda.event()
b = cuda.event()
for B in [1024, 4096, 16384,
          65536]:
    d = cuda.device_array(
        B, np.float32)
    a.record()
    for k in range(0, N, B):
        p = x[k:k + B]
        model.prepare(p)
        d.copy_to_device(p)
        scale[B // 256, 256](d)
    b.record()
    print(B, us(a, b), 'µs')
`, look: [[21, 30]],
  question: 'A batch of 16,384 samples is 16 times a batch of 1,024. How does the time of all 65,536 samples change in the model?',
  choices: {A: 'It is about 13 times less', B: 'It stays the same, because the same bytes are copied', C: 'It is about half'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> 1,929 µs become 144 µs. Each batch pays the same fixed costs, and there are 16 times fewer batches.',
    B: '<strong>Not quite: it is A.</strong> The bytes are the same, but each batch also pays a fixed cost for its copy and its launch. 16 times fewer batches pay it.',
    C: '<strong>Not quite: it is A.</strong> 1,929 µs become 144 µs, about 13 times less. Most of the time of a small batch is a fixed cost that each batch pays.',
    '': '<strong>The answer is A.</strong> 1,929 µs become 144 µs. Each batch pays the same fixed costs, and there are 16 times fewer batches.',
  },
  timeline: {
    cards: [{picture: 'rows', title: 'The whole run', say: 'Each thin bar of the SMs is the kernel of one batch. The 64 small batches at the start take most of the run.'}],
    shows: ['2.67 ms in the model'],
  },
  mapIntro: 'Watch the time of all 65,536 samples, one batch size after the other, on one scale. The times are those of Output, in the model.',
  map: {timeline: ({upto, say}) => sizesPicture(SIZES, {upto, label: say})},
  places: [
    {from: 26, to: 30, upto: 1, say: 'With 1,024 samples in a batch, the loop runs 64 times. Each batch pays 10 µs to start its copy and 20 µs for its kernel. The 64 batches take 1,929 µs.'},
    {from: 21, to: 22, upto: 2, say: 'With 4,096 samples, 16 batches pay the same fixed costs. They take 492 µs, about 4 times less.'},
    {from: 21, to: 22, upto: 3, say: 'With 16,384 samples, 4 batches take 144 µs.'},
    {from: 21, to: 22, upto: 4, say: 'One batch of 65,536 samples takes 101 µs. Only one batch pays the fixed costs. The CPU’s work on the 256 KB now takes 63 µs of it, and that does not shrink with a bigger batch.'},
  ],
  after: `<h3>Where does the time go?</h3>
<p>Each batch pays a fixed cost to start its copy, and one for its launch. In the model these are 10 µs and 20 µs. A small batch is mostly fixed cost.</p>
<p>A bigger batch spreads the fixed costs over more samples. What is left is the time for each byte: the CPU’s work on it, and its way over the link. A bigger batch does not shrink that.</p>
<p>In this model a kernel takes a fixed 20 µs, whatever the size of its batch. So here a bigger batch never makes the kernel slower. On a GPU a kernel takes longer for more samples, and a batch must also fit in the GPU’s memory.</p>
<h3>What removes it</h3>
<p>Choose a batch big enough that the fixed costs are a small part of each batch. After that, a bigger batch gains little, and costs memory.</p>
<h3>On your own machine (optional)</h3>
<p>Time one step of your program for a few batch sizes, as here. The size after which the time for each sample hardly falls is a good start. NVIDIA’s Nsight Systems shows the copies and launches of each batch on its timeline.</p>
<p><a href="https://docs.nvidia.com/nsight-systems/">NVIDIA’s documentation of Nsight Systems</a></p>
<p class="takeaway"><strong>Remember:</strong> every batch pays fixed costs. Make batches big enough that those costs are small next to the work on the samples.</p>`,
  tryIt: 'Make the kernel cost less, <code>model.kernel_us = 2</code> on a new line after line 3. How much do the small batches gain, and the big one?',
  fix: {
    goal: 'The program scores 32,768 samples in batches of 512, and Output should show <code>98304.0</code>. Make the run take less than 500 µs in the model. Change only the batch size, and keep at least 4 batches.',
    program: `from numba import cuda
import numpy as np
from course import model

@cuda.jit
def score(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] = a[i] * 2 + 1

N = 1 << 15
B = 512
x = np.ones(N, np.float32)
y = np.empty(N, np.float32)
d = cuda.device_array(
    B, np.float32)
for k in range(0, N, B):
    p = x[k:k + B]
    model.prepare(p)
    d.copy_to_device(p)
    score[B // 256, 256](d)
    d.copy_to_host(y[k:k + B])
print(y.sum())
`,
    wanted: '98304.0',
    hints: ['How many batches does the loop run, and what does each one pay before its samples count?', 'Each batch pays for two copies and a launch. Fewer, bigger batches pay that less often. Try a batch size that divides 32,768.'],
    solution: [['B = 512', 'B = 4096']],
    timeline: {cards: [{picture: 'rows'}], most: 500, refuse: keep({kernel: {min: 4}, inBytes: {min: 131072}, cpuBytes: {min: 131072}}), hints: ['The run still has many small batches. Which number decides how many?', 'Make <code>B</code> larger, a number that divides 32,768. Each batch then pays its fixed costs for more samples.']},
    again: {find: /N = 1 << 15/, put: 'N = 1 << 14', wanted: '49152.0', words: 'Output shows the wanted number for 32,768 samples, but not for others. The page made it 16,384 samples, and Output was wrong.'},
    pass: 'With 4,096 samples in a batch, 8 batches pay the fixed costs in place of 64. The run takes 366 µs in the model in place of 2.61 ms.',
  },
  done: 'You can time a program for a few batch sizes, and choose a batch big enough that its fixed costs are small.',
};
