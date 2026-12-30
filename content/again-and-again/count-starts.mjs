// SPDX-License-Identifier: MIT
import {threadsPicture} from '../threads.mjs';
import {keptLines} from '../keep-and-reuse/kept-lines.mjs';
const mend = `from numba import cuda
import numpy as np

@cuda.jit
def keep(x, k, n):
    k[n] = x[n] * 3

@cuda.jit
def score(x, k, n, s):
    j = cuda.grid(1)
    s[j] = x[n] * k[j]

text = [1, 2, 0, 3]
t = np.array(text, np.float32)
x = cuda.to_device(t)
k = cuda.device_array_like(x)
z = np.zeros(4, np.float32)
s = cuda.to_device(z)
for n in range(4):
    keep[1, 1](x, k, n)
    for j in range(n + 1):
        score[1, 1](x, k, n, s)
print(s.copy_to_host())
`;
const others = keptLines(mend, ['    for j in range(n + 1):', '        score[1, 1](x, k, n, s)']);
const map = {arrays: [{name: 'x', values: [2, 1, 3, 2]}, {name: 'k', values: ['?', '?', '?', '?']}, {name: 's', values: ['?', '?', '?', '?']}], threads: 1, group: 'one block'};
const K = [1, 0, 2, 1], keysOf = n => K.map((key, j) => j <= n ? key : '?');
// The scores of word n for each kept word, and what s holds after its step.
const S = n => K.map((key, j) => j <= n ? 2 * key : '?'), after = [[2, '?', '?', '?'], [1, 0, '?', '?'], [3, 0, 6, '?'], S(3)];
export default {
  id: 'count-starts', title: 'Count the launches',
  objective: 'Count the launches of a model that writes word by word, and start each kernel once in each step.',
  topics: ['launch overhead'],
  intro: `<p>A language model writes a text one word at a time, and does the same work for each new word. Here each new word keeps its key, which is its number minus 1. Then it gives each kept word a score: its own number times the key of that word.</p>
<ul>
<li>Line 17: <code>starts</code> counts the launches. The program adds 1 after each launch.</li>
<li>Line 21: for word <code>n</code>, the loop starts <code>score</code> once for each kept word, words 0 to n.</li>
</ul>
<figure class="intro-picture">${threadsPicture(map, {}, 'The GPU’s memory holds the four words x, 2, 1, 3 and 2, four empty places k for their keys, and four empty places s for scores. Below them is one thread of one block.')}
<figcaption>Every launch in this program has one thread.</figcaption></figure>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def keep(x, k, n):
    k[n] = x[n] - 1

@cuda.jit
def score(x, k, n, j, s):
    s[j] = x[n] * k[j]

text = [2, 1, 3, 2]
t = np.array(text, np.float32)
x = cuda.to_device(t)
k = cuda.device_array_like(x)
s = cuda.device_array_like(x)
starts = 0
for n in range(4):
    keep[1, 1](x, k, n)
    starts += 1
    for j in range(n + 1):
        score[1, 1](x, k, n, j, s)
        starts += 1
print(starts)
`, look: [[18, 23]],
  question: 'The four words come one after the other. How many launches are there in all?',
  choices: {A: '8', B: '14', C: '4'}, right: 'B',
  why: {
    B: '<strong>Yes, B.</strong> Each word starts <code>keep</code> once, and <code>score</code> once for each kept word. That is 4 launches of <code>keep</code> and 1 + 2 + 3 + 4 = 10 of <code>score</code>.',
    A: '<strong>Not quite: it is B.</strong> <code>keep</code> starts once for each word, but <code>score</code> starts once for each kept word. So the words start it 1 + 2 + 3 + 4 = 10 times, and 4 + 10 is 14.',
    C: '<strong>Not quite: it is B.</strong> Each word needs more than one launch. It starts <code>keep</code> once, and <code>score</code> once for each kept word: 4 + 10 is 14.',
    '': '<strong>The answer is B.</strong> Each word starts <code>keep</code> once, and <code>score</code> once for each kept word. That is 4 launches of <code>keep</code> and 1 + 2 + 3 + 4 = 10 of <code>score</code>.',
  },
  mapIntro: 'Watch the one thread of each launch, and count the launches.',
  map,
  places: [
    {from: 19, to: 20, hold: ['1'], reads: [[0, 'x', 0]], stores: [[0, 'k', 0]], arrays: {k: keysOf(0)}, say: 'Word 0 is new. <code>keep</code> starts one thread, which keeps the key 2 minus 1, which is 1. That is launch 1.'},
    {from: 21, to: 23, hold: ['2'], stores: [[0, 's', 0]], arrays: {k: keysOf(0), s: after[0]}, say: '<code>score</code> starts once for each kept word. Word 0 has one kept word, itself. That is launch 2.'},
    {from: 18, to: 23, hold: ['0'], arrays: {k: keysOf(1), s: after[1]}, say: 'Word 1: one launch of <code>keep</code>, and two of <code>score</code>, one for each kept word. <code>starts</code> is 5.'},
    {from: 18, to: 23, hold: ['2'], arrays: {k: keysOf(3), s: after[3]}, say: 'Word 2 adds 1 + 3 launches, and word 3 adds 1 + 4. <code>starts</code> is 14.'},
    {from: 24, to: 24, arrays: {k: keysOf(3), s: after[3]}, say: 'Output shows 14 launches, for a text of four words.'},
  ],
  after: `<h3>What does a launch cost?</h3>
<p>The chapter “Where does the time go?” gave each launch a fixed cost in its model: a kernel took 20 µs, whatever it did. Part of such a cost comes from the launch itself. For each launch the CPU prepares the kernel and sends it to the GPU, and the GPU sets up its blocks. That takes time of its own, however little the kernel does. This time is called the <strong>launch overhead</strong>. Here each launch has one thread, so the launches are most of the work.</p>
<p>A step can start <code>score</code> once, with one thread for each kept word. Then each word needs two launches, and the text of four words needs 8.</p>
<p>The step of every word starts the same kernels in the same order. Some GPU libraries can record the launches of one step once, and replay the record for each word. The simulated GPU of this course cannot record and replay, so this page cannot show it or measure it.</p>
<p class="takeaway"><strong>Remember:</strong> count the launches of each step. Start each kernel once, with one thread for each piece of work, and not once for each piece.</p>`,
  tryIt: 'Let only three words come: make line 18 <code>for n in range(3):</code>. How many launches are there now?',
  fix: {
    goal: 'Here <code>score</code> is written for one thread for each kept word, but the loop starts it once for each kept word, with one thread. Output should show the scores of word 3, <code>[ 9. 18.  0. 27.]</code>, with 8 launches in all. Change the loop of <code>score</code> into one launch.',
    program: mend, wanted: '[ 9. 18.  0. 27.]',
    hints: ['Thread j of <code>score</code> works on kept word j. How many threads does one launch need for word <code>n</code>?', 'One launch with one thread for each of the words 0 to n does the work of the whole loop.'],
    refuse: source => others(source) ? '' : 'Change only the loop that starts <code>score</code>, and leave the other lines as they were.',
    solution: [['    for j in range(n + 1):\n        score[1, 1](x, k, n, s)\n', '    m = n + 1\n    score[1, m](x, k, n, s)\n']],
    cycles: {
      cards: [],
      judge: launches => launches.length === 8 ? '' : `The program starts ${launches.length} ${launches.length === 1 ? 'launch' : 'launches'}. Start <code>keep</code> once and <code>score</code> once for each word: 8 in all.`,
    },
    again: {find: /text = \[1, 2, 0, 3\]/, put: 'text = [2, 0, 1, 2]', wanted: '[12.  0.  6. 12.]', words: 'The scores are right for this text, but not for other ones. Let the kernels work them out from the words.'},
    pass: 'Each word now needs two launches. One launch of <code>score</code> has a thread for each kept word, so it does the work of the whole loop.',
  },
  done: 'You can count the launches of each step, and start each kernel once with enough threads.',
};
