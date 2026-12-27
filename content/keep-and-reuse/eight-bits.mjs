// SPDX-License-Identifier: MIT
import {threadsPicture} from '../threads.mjs';
import {keptLines} from './kept-lines.mjs';
const mend = `from numba import cuda
import numpy as np

@cuda.jit
def pack(k, s, q):
    i = cuda.grid(1)
    q[i] = round(k[i] / s)

@cuda.jit
def unpack(q, s, back):
    i = cuda.grid(1)
    back[i] = q[i] * s

keys = [0.4, -0.9, 2.54, -1.1]
a = np.array(keys, np.float32)
k = cuda.to_device(a)
e = np.zeros(4, np.int8)
q = cuda.to_device(e)
back = cuda.device_array_like(k)
s = 0.01
pack[1, 4](k, s, q)
unpack[1, 4](q, s, back)
print(back.copy_to_host().round(2))
`;
const others = keptLines(mend, ['s = 0.01']);
const map = {arrays: [{name: 'k', values: ['.5', '-.7', '.9', '-.3']}, {name: 'q', values: ['?', '?', '?', '?']}], threads: 4, group: 'one block'};
const Q = ['2', '-2', '3', '-1'], B = ['.6', '-.6', '.9', '-.3'], all = [0, 1, 2, 3];
export default {
  id: 'eight-bits', title: 'Keys in 8 bits',
  objective: 'Keep keys in one byte each, with a scale, and see what that costs.',
  topics: ['quantization', 'int8'],
  intro: `<p>A model keeps the <strong>key</strong> of each word, a number that says what the word offers, so that later words can read it. Kept keys take memory. A number of the type <code>np.float32</code> takes 4 bytes. A real model keeps thousands of numbers for each word, so the kept keys can fill the GPU’s memory. The type <code>np.int8</code> takes 1 byte, which is 8 bits, and holds the whole numbers from -128 to 127.</p>
<ul>
<li>Line 7: <code>round</code> gives the nearest whole number. Thread i divides key i by the <strong>scale</strong> <code>s</code>, rounds it, and keeps the result in <code>q</code>, an array of <code>np.int8</code>.</li>
<li>Line 12: when a key is needed again, a thread multiplies the whole number by the scale.</li>
</ul>
<figure class="intro-picture">${threadsPicture(map, {}, 'The GPU’s memory holds four keys k, 0.5, -0.7, 0.9 and -0.3, and four empty places q of one byte each. Below them are four threads of one block.')}
<figcaption>Thread i keeps key i in <code>q[i]</code>. Later it makes a key again from <code>q[i]</code>.</figcaption></figure>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def pack(k, s, q):
    i = cuda.grid(1)
    q[i] = round(k[i] / s)

@cuda.jit
def unpack(q, s, back):
    i = cuda.grid(1)
    back[i] = q[i] * s

keys = [0.5, -0.7, 0.9, -0.3]
a = np.array(keys, np.float32)
k = cuda.to_device(a)
e = np.zeros(4, np.int8)
q = cuda.to_device(e)
back = cuda.device_array_like(k)
s = 0.3
pack[1, 4](k, s, q)
unpack[1, 4](q, s, back)
print(back.copy_to_host().round(1))
`, look: [[7, 7], [12, 12]],
  question: 'The keys go into one byte each and come back. What will Output show?',
  choices: {A: '[ 0.5 -0.7  0.9 -0.3]', B: '[ 0.6 -0.6  0.9 -0.3]', C: '[0.6 0.6 0.9 0.3]'}, right: 'B',
  why: {
    B: '<strong>Yes, B.</strong> 0.5 / 0.3 is 1.67, which rounds to 2, and 2 × 0.3 is 0.6. A key comes back as a whole number of scales, so it can move a little.',
    A: '<strong>Not quite: it is B.</strong> Rounding loses a part of each key. 0.5 / 0.3 is 1.67, which rounds to 2, and 2 × 0.3 is 0.6.',
    C: '<strong>Not quite: it is B.</strong> <code>np.int8</code> holds numbers below 0 too, down to -128. So -0.7 / 0.3, which is -2.33, is kept as -2, and comes back as -0.6.',
    '': '<strong>The answer is B.</strong> 0.5 / 0.3 is 1.67, which rounds to 2, and 2 × 0.3 is 0.6. A key comes back as a whole number of scales, so it can move a little.',
  },
  mapIntro: 'Watch what each thread holds. The picture writes a number without its first 0: .5 stands for 0.5.',
  map,
  places: [
    {from: 7, to: 7, hold: Q, reads: all.map(i => [i, 'k', i]), stores: all.map(i => [i, 'q', i]), arrays: {q: Q}, say: 'Each thread divides its key by the scale, 0.3, and rounds. 0.5 / 0.3 is 1.67, so thread 0 keeps 2. -0.7 / 0.3 is -2.33, so thread 1 keeps -2.'},
    {from: 12, to: 12, hold: B, reads: all.map(i => [i, 'q', i]), arrays: {q: Q}, say: '<code>unpack</code>: each thread multiplies its whole number by 0.3, and stores the key in <code>back</code>, which is not in the picture. 2 × 0.3 is 0.6, and -2 × 0.3 is -0.6.'},
    {from: 23, to: 23, arrays: {q: Q}, say: 'Output shows the keys as they came back. Two of them moved by 0.1.'},
  ],
  after: `<h3>What does a byte cost?</h3>
<p>Each key now takes one byte and not four, so the same memory holds four times as many keys. The price is a small error: a key comes back as a whole number of scales. So it can move by up to half a scale, here 0.15.</p>
<p>A smaller scale gives smaller errors. But every key must still fit: divided by the scale, it must stay between -128 and 127. So the best scale is the key farthest from 0, without its minus sign, divided by 127.</p>
<p>Keeping numbers in fewer bits, with a scale, is called <strong>quantization</strong>.</p>
<p class="takeaway"><strong>Remember:</strong> keep a key in one byte as a whole number of scales. Choose the scale so that the key farthest from 0 becomes 127 or -127.</p>`,
  tryIt: 'Make the scale smaller: <code>s = 0.01</code>. How close do the keys come back now?',
  fix: {
    goal: 'These keys go into one byte each and come back. The key 2.54 comes back as -0.02. Change one line: choose the scale so that the key farthest from 0, 2.54, becomes 127.',
    program: mend, wanted: '[ 0.4  -0.9   2.54 -1.1 ]',
    hints: ['What is 2.54 divided by your scale <code>s</code>? The goal wants exactly 127.', 'Divided by the scale, 2.54 should become 127, the largest number that fits into one byte. Which scale gives that?'],
    refuse: source => others(source) ? '' : `Change only the line of the scale, and leave the other lines as they were.${/^e = np\.zeros\(4, np\.int8\)/m.test(source) ? '' : ' The keys should still go into one byte each, <code>np.int8</code>.'}`,
    solution: [['s = 0.01', 's = 0.02']],
    again: {find: /keys = \[0\.4, -0\.9, 2\.54, -1\.1\]/, put: 'keys = [-2.54, 1.2, 0.06, 2.0]', wanted: '[-2.54  1.2   0.06  2.  ]', words: 'The keys are right for these numbers, but not for other ones. Let the kernels keep and give back the keys.'},
    pass: 'With the scale 0.02, the key 2.54 becomes 127, the largest number that fits into one byte. Every other key is nearer to 0, so it fits too.',
  },
  done: 'You can keep keys in one byte each, and choose a scale that fits the key farthest from 0.',
};
