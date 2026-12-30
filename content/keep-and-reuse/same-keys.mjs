// SPDX-License-Identifier: MIT
import {threadsPicture} from '../threads.mjs';
import {keptLines} from './kept-lines.mjs';
const mend = `from numba import cuda
import numpy as np

@cuda.jit
def keys(x, k, first, made):
    j = first + cuda.grid(1)
    k[j] = x[j] * 2
    cuda.atomic.add(made, 0, 1)

words = [2, 7, 1, 8]
w = np.array(words, np.float32)
x = cuda.to_device(w)
k = cuda.device_array_like(x)
zero = np.zeros(1, np.int32)
made = cuda.to_device(zero)
for n in range(4):
    keys[1, n + 1](x, k, 0, made)
got = k.copy_to_host()
print(got, made.copy_to_host())
`;
const others = keptLines(mend, ['    keys[1, n + 1](x, k, 0, made)']);
// A launch in the loop whose third number is worked out from n should be just n. A launch that begins
// at 0 goes on to the hints.
const NEW_WORD = source => {
  const launch = /^ {4}keys\s*\[[^\]\n]*\]\s*\(([^)\n]*)\)/m.exec(source);
  if (!launch || launch[0] === '    keys[1, n + 1](x, k, 0, made)') return '';
  const third = launch[1].split(',')[2] ?? '';
  return !/\bn\b/.test(third) || /^\s*n\s*$/.test(third) ? '' : 'At step <code>n</code> the new word is word <code>n</code>. Let the launch begin there: its third number is <code>n</code>.';
};
const map = {arrays: [{name: 'x', values: [3, 1, 4, 1, 5]}, {name: 'k', values: ['?', '?', '?', '?', '?']}, {name: 'made', values: [0]}], threads: 5, group: 'one block'};
const K = [6, 2, 8, 2, 10], keysOf = n => K.map((key, j) => j < n ? String(key) : '?');
const run = n => K.map((key, j) => j < n ? String(key) : '');
const stores = n => Array.from({length: n}, (_, j) => [j, 'k', j]);
export default {
  id: 'same-keys', title: 'The same keys again',
  objective: 'Count how often a model that writes word by word makes the same key again.',
  topics: ['KV cache'],
  intro: `<p>A language model writes a text one word at a time. At each step the newest word looks at all the words so far. For that, each word needs its key, which says what the word offers. In this chapter a key is just one number. Here a word is one number too, and its key is that number times 2.</p>
<ul>
<li>Line 16: <code>range(1, 6)</code> counts from 1 up to 5. At step <code>n</code> the text has <code>n</code> words.</li>
<li>Line 17: at each step the program starts the kernel with one thread for each word so far. Thread j makes the key of word j, and adds 1 to <code>made</code>.</li>
</ul>
<figure class="intro-picture">${threadsPicture(map, {}, 'The GPU’s memory holds the five words x, 3, 1, 4, 1 and 5, five empty places k for their keys, and a counter made at 0. Below it are five threads of one block.')}
<figcaption>Thread j makes the key of word j. At step 1 only thread 0 runs, at step 5 all five.</figcaption></figure>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def keys(x, k, made):
    j = cuda.grid(1)
    k[j] = x[j] * 2
    cuda.atomic.add(made, 0, 1)

words = [3, 1, 4, 1, 5]
w = np.array(words, np.float32)
x = cuda.to_device(w)
k = cuda.device_array_like(x)
zero = np.zeros(1, np.int32)
made = cuda.to_device(zero)
for n in range(1, 6):
    keys[1, n](x, k, made)
print(made.copy_to_host())
`, look: [[16, 17]],
  question: 'The text grows to five words. How many keys does the GPU make in all?',
  choices: {A: '[5]', B: '[15]', C: '[25]'}, right: 'B',
  why: {
    B: '<strong>Yes, B.</strong> Step 1 makes 1 key, step 2 makes 2, and step 5 makes 5. That is 1 + 2 + 3 + 4 + 5 = 15 keys, for a text of five words.',
    A: '<strong>Not quite: it is B.</strong> Five keys would be enough, one for each word. But at each step the program makes the keys of all the words so far: 1 + 2 + 3 + 4 + 5 = 15.',
    C: '<strong>Not quite: it is B.</strong> Not every step starts five threads. Step <code>n</code> starts <code>n</code> threads, so the steps make 1 + 2 + 3 + 4 + 5 = 15 keys.',
    '': '<strong>The answer is B.</strong> Step 1 makes 1 key, step 2 makes 2, and step 5 makes 5. That is 1 + 2 + 3 + 4 + 5 = 15 keys, for a text of five words.',
  },
  mapIntro: 'Watch which threads run at each step, and the counter <code>made</code>.',
  map,
  places: [
    {from: 16, to: 17, hold: run(1), reads: [[0, 'x', 0]], stores: stores(1), arrays: {k: keysOf(1), made: [1]}, say: 'Step 1: the text has one word. One thread makes its key, 3 × 2 = 6, and <code>made</code> is 1.'},
    {from: 16, to: 17, hold: run(2), reads: [[0, 'x', 0], [1, 'x', 1]], stores: stores(2), arrays: {k: keysOf(2), made: [3]}, say: 'Step 2: two threads run. Thread 0 makes the key 6 again, the same as at step 1. <code>made</code> is 1 + 2 = 3.'},
    {from: 16, to: 17, hold: run(3), stores: stores(3), arrays: {k: keysOf(3), made: [6]}, say: 'Step 3: three threads run, and two of the keys were made before. <code>made</code> is 6.'},
    {from: 16, to: 17, hold: run(5), stores: stores(5), arrays: {k: keysOf(5), made: [15]}, say: 'Steps 4 and 5 start four and five threads. <code>made</code> is 6 + 4 + 5 = 15.'},
    {from: 18, to: 18, arrays: {k: keysOf(5), made: [15]}, say: 'Output shows 15. Only 5 of these keys were new.'},
  ],
  after: `<h3>Why make a key again?</h3>
<p>The key of a word does not change when later words come. Word 0 has the key 6 at every step. So the program did the same work again and again.</p>
<p>A model can keep the keys in the GPU’s memory, and make only the key of the new word at each step. Then a text of five words needs five keys. A text of 1,000 words needs 1,000 keys and not 500,500.</p>
<p>Keys that a model keeps are one half of its <strong>KV cache</strong>. K is short for key. V is short for value, a second number that the model keeps for each word.</p>
<p class="takeaway"><strong>Remember:</strong> a result that the next word needs again can stay in the GPU’s memory. Make it once, and keep it.</p>`,
  tryIt: 'Add a last line, <code>print(k.copy_to_host())</code>. Which keys does the program keep at the end?',
  fix: {
    goal: 'This program should make the key of each word once, when the word comes. Output shows the right keys, but <code>made</code> is 10 and not 4. Here thread i makes the key of word <code>first</code> + i. In the kernel, <code>j</code> is that word. Change one line, so that each step makes only the key of the new word <code>n</code>.',
    program: mend, wanted: '[ 4. 14.  2. 16.] [4]',
    refuse: source => !others(source) ? 'Change only the line that starts <code>keys</code> in the loop, and leave the other lines as they were.' : /\bif\b/.test(source.replace(/#.*$/gm, '')) ? 'Make the key of the new word at every step, without an <code>if</code>.' : NEW_WORD(source),
    hints: ['At step <code>n</code>, which word is new? How many threads does it need?', 'Thread i makes the key of word <code>first</code> + i. Start one thread, and let it begin at word <code>n</code>.'],
    solution: [['    keys[1, n + 1](x, k, 0, made)', '    keys[1, 1](x, k, n, made)']],
    again: {find: /words = \[2, 7, 1, 8\]/, put: 'words = [5, 0, 3, 6]', wanted: '[10.  0.  6. 12.] [4]', words: 'The output is right for these words, but not for other ones. Let the kernel make the keys from the words.'},
    pass: 'Each step now makes one key, the key of the new word, and keeps it in its place. The other keys stay from the steps before.',
  },
  done: 'You can see when a model makes the same result again, and keep it instead.',
};
