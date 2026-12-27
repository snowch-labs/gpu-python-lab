// SPDX-License-Identifier: MIT
import {threadsPicture} from '../threads.mjs';
import {keptLines} from './kept-lines.mjs';
const mend = `from numba import cuda
import numpy as np

@cuda.jit
def keep(x, k, first):
    j = first + cuda.grid(1)
    k[j] = x[j] + 1

text = [2, 7, 1, 8, 2, 8, 1]
t = np.array(text, np.float32)
x = cuda.to_device(t)
z = np.zeros(7, np.float32)
k = cuda.to_device(z)
keep[1, 1](x, k, 0)
for n in range(5, 7):
    keep[1, 1](x, k, n)
print(k.copy_to_host())
`;
const others = keptLines(mend, ['keep[1, 1](x, k, 0)']);
const X = [3, 1, 4, 1, 5, 9, 2], K = X.map(x => x * 2);
const map = {arrays: [{name: 'x', values: X}, {name: 'k', values: X.map(() => 0)}], threads: 4, group: 'one block'};
const keysOf = n => K.map((key, j) => j < n ? key : 0), one = key => [String(key), '', '', ''];
export default {
  id: 'prompt-first', title: 'The prompt at once, then word by word',
  objective: 'Make the keys of the prompt side by side, then the key of each new word in its own launch.',
  topics: ['prefill', 'decode'],
  intro: `<p>Each word needs a <strong>key</strong>, a number that says what the word offers to the words that look at it. The text that a person gives a language model is called the <strong>prompt</strong>. Here the prompt is four words, 3, 1, 4 and 1. Then the model adds three new words, 5, 9 and 2. In this program the new words are given, because no model chooses them here.</p>
<ul>
<li>Line 13: the array <code>k</code> has room for the keys of all seven words. It starts with 0 in each place.</li>
<li>Line 14: one launch with four threads makes the keys of the prompt. Thread i makes the key of word <code>first</code> + i. In the kernel, <code>j</code> is that word.</li>
<li>Lines 16 and 17: each new word gets a launch of its own, with one thread.</li>
</ul>
<figure class="intro-picture">${threadsPicture(map, {}, 'The GPU’s memory holds the seven words x, 3, 1, 4, 1, 5, 9 and 2, and seven places k for their keys, each 0. Below them are four threads of one block.')}
<figcaption>The first four words are the prompt. The key of a word is its number times 2.</figcaption></figure>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def keep(x, k, first):
    j = first + cuda.grid(1)
    k[j] = x[j] * 2

text = [3, 1, 4, 1, 5, 9, 2]
t = np.array(text, np.float32)
x = cuda.to_device(t)
z = np.zeros(7, np.float32)
k = cuda.to_device(z)
keep[1, 4](x, k, 0)
print(k.copy_to_host())
for n in range(4, 7):
    keep[1, 1](x, k, n)
print(k.copy_to_host())
`, look: [[13, 15]],
  question: 'Line 15 prints the keys after the prompt, and line 18 after the new words. What will Output show?',
  choices: {A: '[6. 2. 8. 2. 0. 0. 0.]\n[ 6.  2.  8.  2. 10. 18.  4.]', B: '[ 6.  2.  8.  2. 10. 18.  4.]\n[ 6.  2.  8.  2. 10. 18.  4.]', C: '[6. 0. 0. 0. 0. 0. 0.]\n[ 6.  0.  0.  0. 10. 18.  4.]'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> One launch with four threads made the four keys of the prompt at once. The places of the new words are still 0.',
    B: '<strong>Not quite: it is A.</strong> At line 15 the new words have not come yet. Only the keys of the prompt are there, and the other places are still 0.',
    C: '<strong>Not quite: it is A.</strong> The launch at line 14 has four threads, one for each word of the prompt. So it makes four keys at once, and not one.',
    '': '<strong>The answer is A.</strong> One launch with four threads made the four keys of the prompt at once. The places of the new words are still 0.',
  },
  mapIntro: 'Watch the kept keys <code>k</code> fill up from the left.',
  map,
  places: [
    {from: 14, to: 14, hold: K.slice(0, 4).map(String), reads: [0, 1, 2, 3].map(j => [j, 'x', j]), stores: [0, 1, 2, 3].map(j => [j, 'k', j]), arrays: {k: keysOf(4)}, say: 'The prompt: four threads read the four words, and each stores its key. They work side by side, in one launch.'},
    {from: 15, to: 15, arrays: {k: keysOf(4)}, say: 'The program prints the keys. The places of the new words are still 0.'},
    {from: 16, to: 17, hold: one(10), reads: [[0, 'x', 4]], stores: [[0, 'k', 4]], arrays: {k: keysOf(5)}, say: 'Word 4 comes. One thread starts at word 4 and makes its key, 5 × 2 = 10. The keys of the prompt stay where they are.'},
    {from: 16, to: 17, hold: one(4), reads: [[0, 'x', 6]], stores: [[0, 'k', 6]], arrays: {k: keysOf(7)}, say: 'Words 5 and 6 come the same way, each in a launch of its own. Their keys are 18 and 4.'},
    {from: 18, to: 18, arrays: {k: keysOf(7)}, say: 'Output shows all seven keys. Each key was made once.'},
  ],
  after: `<h3>Why the prompt at once?</h3>
<p>All words of the prompt are known at the start. So many threads can make their keys side by side, in one launch.</p>
<p>A new word is not known until the step before it has ended, because the model chooses it from the words so far. So the new words come one at a time, each in a launch of its own.</p>
<p>A model keeps a second number for each word too, its <strong>value</strong>: the number that it passes on to each word that looks at it. A word looks at itself too. Kept keys and values are often called the <strong>KV cache</strong>. The array has room for the longest text, and fills up from the left.</p>
<p>Filling the KV cache from the whole prompt is called <strong>prefill</strong>. Going on with one word at a time is called <strong>decode</strong>.</p>
<p class="takeaway"><strong>Remember:</strong> make the keys of the whole prompt in one launch. Then each new word adds its key to the kept array, in a launch of its own.</p>`,
  tryIt: 'Give the prompt only three words: change line 14 to <code>keep[1, 3](x, k, 0)</code>. What happens to the key of word 3?',
  fix: {
    goal: 'Here the prompt is the first five words, and words 5 and 6 are new. The key of a word is its number + 1. Output should show the keys of all seven words, but four of them are 0. Change one line.',
    program: mend, wanted: '[3. 8. 2. 9. 3. 9. 2.]',
    hints: ['Which keys are 0? Which launch should have made them?', 'The prompt has five words, so its launch needs five threads.'],
    solution: [['keep[1, 1](x, k, 0)', 'keep[1, 5](x, k, 0)']],
    refuse: source => {
      if (!others(source)) return 'Change only the launch for the prompt, and leave the other lines as they were. Words 5 and 6 are new, so they still come one at a time.';
      const inside = /^keep\s*\[([^\]\n]*)\]/m.exec(source);
      if (!inside) return '';
      const two = /^\s*(\d+)\s*,\s*(\d+)\s*$/.exec(inside[1]);
      if (!two) return 'Write the launch for the prompt with two whole numbers, as in the given line.';
      return two[1] * two[2] > 5 ? 'The prompt has five words, so its launch makes five keys. A larger launch makes the keys of the new words too, and the loop makes them again.' : '';
    },
    again: {find: /text = \[2, 7, 1, 8, 2, 8, 1\]/, put: 'text = [4, 0, 6, 1, 3, 5, 9]', wanted: '[ 5.  1.  7.  2.  4.  6. 10.]', words: 'The keys are right for this text, but not for other ones. Let the kernel make the keys from the words.'},
    pass: 'One launch now makes the five keys of the prompt side by side. Then each new word adds its own key.',
  },
  done: 'You can fill a kept array: the prompt at once, then one new word at a time.',
};
