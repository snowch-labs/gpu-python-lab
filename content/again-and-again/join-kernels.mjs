// SPDX-License-Identifier: MIT
import {threadsPicture} from '../threads.mjs';
import {keptLines} from '../keep-and-reuse/kept-lines.mjs';
const mend = `from numba import cuda
import numpy as np

@cuda.jit
def val(x, v, n):
    v[n] = x[n] * 5

@cuda.jit
def both(x, k, v, n):
    k[n] = x[n] + 2
    # The work of val goes here.

text = [2, 0, 3]
t = np.array(text, np.float32)
x = cuda.to_device(t)
z = np.zeros(3, np.float32)
k = cuda.to_device(z)
v = cuda.to_device(z)
for n in range(3):
    both[1, 1](x, k, v, n)
print(k.copy_to_host())
print(v.copy_to_host())
`;
const others = keptLines(mend, ['    # The work of val goes here.']);
const map = {arrays: [{name: 'x', values: [3, 1, 4]}, {name: 'k', values: [0, 0, 0]}, {name: 'v', values: [0, 0, 0]}], threads: 1, group: 'one block'};
const program = `from numba import cuda
import numpy as np

@cuda.jit
def key(x, k, v, n):
    k[n] = x[n] * 2

@cuda.jit
def val(x, k, v, n):
    v[n] = x[n] + 1

@cuda.jit
def both(x, k, v, n):
    k[n] = x[n] * 2
    v[n] = x[n] + 1

text = [3, 1, 4]
t = np.array(text, np.float32)
z = np.zeros(3, np.float32)
k = cuda.to_device(z)
v = cuda.to_device(z)
x = cuda.to_device(t)
key[1, 1](x, k, v, 0)
val[1, 1](x, k, v, 0)
x = cuda.to_device(t)
both[1, 1](x, k, v, 1)
print(k.copy_to_host())
print(v.copy_to_host())
`;
export default {
  id: 'join-kernels', title: 'One kernel in place of two',
  objective: 'Join two small kernels of each step into one, and compare their cycles.',
  topics: ['kernel fusion'],
  intro: `<p>Each new word of a language model needs a key and a value, two numbers made from the word. Here the key is the word times 2, and the value is the word + 1. Word 0 gets them from two kernels, <code>key</code> and <code>val</code>. Word 1 gets them from one kernel, <code>both</code>, which does the work of the two.</p>
<p>The model GPU on this page counts the cycles of each launch, the ticks of the GPU’s clock. Line 25 copies the words to the GPU again, for <code>both</code>. So <code>both</code> starts from words that no launch has read yet, as <code>key</code> did.</p>
<figure class="intro-picture">${threadsPicture(map, {}, 'The GPU’s memory holds three words x, 3, 1 and 4, and three places each for keys k and values v, all 0. Below them is one thread of one block.')}
<figcaption>Every launch here has one thread, for one word.</figcaption></figure>`,
  program, look: [[22, 26]],
  question: 'Word 0 takes two launches, word 1 takes one. In this model GPU, how do their cycles compare?',
  choices: {A: '<code>both</code> takes fewer cycles than <code>key</code> and <code>val</code> together', B: '<code>both</code> takes as many cycles as <code>key</code> and <code>val</code> together', C: '<code>both</code> takes more cycles than <code>key</code> and <code>val</code> together'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> <code>both</code> takes a few more cycles than <code>key</code>, but far fewer cycles than the two launches together. Each launch waits for memory once, so two launches wait twice, and <code>both</code> waits once.',
    B: '<strong>Not quite: it is A.</strong> <code>both</code> does the same work, but in one launch. Each launch waits for memory, and <code>both</code> waits only once. So it takes far fewer cycles than the two launches together.',
    C: '<strong>Not quite: it is A.</strong> <code>both</code> has one line more than <code>key</code>, but the two launches each wait for memory. <code>both</code> waits once, so it takes far fewer cycles than the two together.',
    '': '<strong>The answer is A.</strong> <code>both</code> takes a few more cycles than <code>key</code>, but far fewer cycles than the two launches together. Each launch waits for memory once, so two launches wait twice, and <code>both</code> waits once.',
  },
  cycles: {
    cards: [{picture: 'bars', launches: [0, 1, 2], title: 'Three launches', say: 'Word 0 takes the first two, word 1 the third.'}],
    shows: [],
  },
  mapIntro: 'Watch what each launch does with the word that it works on.',
  map,
  places: [
    {from: 23, to: 23, hold: ['6'], reads: [[0, 'x', 0]], stores: [[0, 'k', 0]], arrays: {k: [6, 0, 0]}, say: '<code>key</code> reads word 0, 3, and stores its key, 6. Most of the cycles of this launch go to waiting: for the word from memory, and for its store.'},
    {from: 24, to: 24, hold: ['4'], reads: [[0, 'x', 0]], stores: [[0, 'v', 0]], arrays: {k: [6, 0, 0], v: [4, 0, 0]}, say: '<code>val</code> reads word 0 again and stores its value, 4. This launch has its own waits, even for so little work.'},
    {from: 26, to: 26, hold: ['2'], reads: [[0, 'x', 1]], stores: [[0, 'k', 1], [0, 'v', 1]], arrays: {k: [6, 2, 0], v: [4, 2, 0]}, say: '<code>both</code> reads word 1 once, and stores its key and its value. It waits for memory only once.'},
    {from: 27, to: 28, arrays: {k: [6, 2, 0], v: [4, 2, 0]}, say: 'Output shows the keys and the values. The cycles below Output show the three launches side by side.'},
  ],
  after: `<h3>Why does one launch cost less?</h3>
<p>In this model GPU most cycles of a small launch go to waiting: for the numbers from memory, and for the stores to end. Two launches wait twice. One launch that does both jobs waits once, and it reads the word only once.</p>
<p>So when the step of each word starts several small kernels one after the other, joining them saves cycles and launches. Real GPUs differ, so this page only counts the cycles of its model GPU.</p>
<p>Joining kernels like this is called <strong>kernel fusion</strong>.</p>
<h3>On your own machine (optional)</h3>
<p>With an NVIDIA GPU, NVIDIA’s profiler Nsight Systems shows each launch on a timeline, so the gaps between many short kernels show. Compare <code>key</code> and <code>val</code> with <code>both</code> there.</p>
<p><a href="https://docs.nvidia.com/nsight-systems/">NVIDIA’s documentation of Nsight Systems</a></p>
<p class="takeaway"><strong>Remember:</strong> when two small kernels work on the same word one after the other, join them into one kernel. It reads once, waits once and starts once.</p>`,
  tryIt: 'Give <code>both</code> no fresh copy: put <code>#</code> before line 25. How many cycles does <code>both</code> take now?',
  fix: {
    goal: 'This program should keep the key and the value of each word with one launch for each word. The kernel <code>both</code> does not do the work of <code>val</code> yet, so every value is 0. Change one line of <code>both</code>.',
    program: mend, wanted: '[4. 2. 5.]\n[10.  0. 15.]',
    hints: ['Which line stores the value of a word? Which kernel holds it now?', 'Copy the line of <code>val</code> into the place of the comment in <code>both</code>, with the same indent.'],
    refuse: source => others(source) ? '' : 'Change only the comment in <code>both</code>, and leave the other lines as they were.',
    solution: [['    # The work of val goes here.\n', '    v[n] = x[n] * 5\n']],
    cycles: {
      cards: [],
      judge: launches => launches.length === 3 ? '' : `The program starts ${launches.length} ${launches.length === 1 ? 'launch' : 'launches'}. Let <code>both</code> do the work of <code>val</code> too, so that each word needs one launch.`,
    },
    again: {find: /text = \[2, 0, 3\]/, put: 'text = [1, 4, 0]', wanted: '[3. 6. 2.]\n[ 5. 20.  0.]', words: 'The keys and values are right for this text, but not for other ones. Let the kernel work them out from the words.'},
    pass: '<code>both</code> now keeps the key and the value of a word in one launch, so each word needs one launch.',
  },
  done: 'You can join two small kernels of each step into one, and see why it takes fewer cycles.',
};
