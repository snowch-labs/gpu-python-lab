// SPDX-License-Identifier: MIT
import {layersPicture} from '../layers.mjs';
import {keptLines} from './kept-lines.mjs';
const kernel = `from numba import cuda
import numpy as np

@cuda.jit
def keep(kv, n, used):
    layer = cuda.blockIdx.x
    i = cuda.threadIdx.x
    kv[layer, n, i] = 1
    cuda.atomic.add(used, 0, 4)

`;
const mend = `${kernel}room = 512
layers = 4
size = 8
word = size * 4
words = room // word
s = (layers, words, size)
z = np.zeros(s, np.float32)
kv = cuda.to_device(z)
u = np.zeros(1, np.int32)
used = cuda.to_device(u)
for n in range(words):
    keep[layers, size](kv, n, used)
print(words, used.copy_to_host())
`;
const others = keptLines(mend, ['word = size * 4', 'words = room // word']);
const map = {layers: {words: 3}};
export default {
  id: 'cache-size', title: 'How large the cache gets',
  objective: 'Count the bytes that each new word adds to the KV cache, and work out how many words fit.',
  topics: ['context length', 'layer'],
  intro: `<p>A language model keeps two things for each word. The <strong>key</strong> says what the word offers, and the <strong>value</strong> is what the word passes on to others. The kept keys and values are the <strong>KV cache</strong>. A model works in <strong>layers</strong>, one after the other, and each layer has keys and values of its own.</p>
<p>Here a small model has two layers, and a text of three words comes one word at a time. A key is one number, and so is a value.</p>
<ul>
<li>Line 11 makes room for 2 layers. Each layer has room for 3 words, with 2 numbers for each word. A number of the type <code>np.float32</code> takes 4 bytes.</li>
<li>Line 16 starts one block for each layer. In each block, thread 0 keeps the key of word <code>n</code>, and thread 1 keeps the value. In a real model layer 1 waits for layer 0. Only the room matters here, so one launch stores in both layers, and line 8 stores a 1 for each number.</li>
<li>Line 9: each thread adds the 4 bytes of its number to <code>used</code>.</li>
</ul>
<figure class="intro-picture">${layersPicture(map, {}, 'The GPU’s memory holds a table for layer 0 and a table for layer 1. Each has a row for each of the three words, with a place for the key and a place for the value. All places hold 0. The count used is 0 bytes. Below are two blocks with two threads each.')}
<figcaption>The cache before the first word comes. The circles are the threads, with their numbers.</figcaption></figure>`,
  program: `${kernel}z = np.zeros((2, 3, 2), np.float32)
kv = cuda.to_device(z)
u = np.zeros(1, np.int32)
used = cuda.to_device(u)
for n in range(3):
    keep[2, 2](kv, n, used)
    print(used.copy_to_host())
`, look: [[6, 9], [15, 17]],
  question: 'Line 17 prints <code>used</code> after each word. What will Output show?',
  choices: {A: '[8]\n[16]\n[24]', B: '[16]\n[16]\n[16]', C: '[16]\n[32]\n[48]'}, right: 'C',
  why: {
    C: '<strong>Yes, C.</strong> Each word brings a key and a value for both layers. That is 4 numbers of 4 bytes, so each word adds 16 bytes.',
    A: '<strong>Not quite: it is C.</strong> A key and a value take 8 bytes, but that is one layer only. The model has two layers, so each word adds 16 bytes.',
    B: '<strong>Not quite: it is C.</strong> A new word does not take the place of the word before it. All kept words stay, so each word adds its 16 bytes to the others.',
    '': '<strong>The answer is C.</strong> Each word brings a key and a value for both layers. That is 4 numbers of 4 bytes, so each word adds 16 bytes.',
  },
  mapIntro: 'Watch both layers fill up, word by word. The circles are the threads of the two blocks.',
  map,
  places: [
    {from: 16, to: 16, busy: true, say: 'Word 0 comes. Two blocks start, one for each layer, with two threads each.'},
    {from: 8, to: 8, busy: true, kept: 1, fresh: 0, say: 'Thread 0 of each block keeps the key of word 0, and thread 1 keeps the value. So the word takes two places in each layer.'},
    {from: 9, to: 9, busy: true, kept: 1, used: 16, counts: true, say: 'Each of the four threads adds 4 bytes. After word 0, <code>used</code> is 16.'},
    {from: 15, to: 17, busy: true, kept: 2, fresh: 1, used: 32, counts: true, say: 'Word 1 takes the next two places in each layer. The numbers of word 0 stay where they are, so <code>used</code> is 32.'},
    {from: 15, to: 17, busy: true, kept: 3, fresh: 2, used: 48, counts: true, say: 'Word 2 adds 16 bytes too. The array <code>kv</code> is full now, with 48 bytes.'},
  ],
  after: `<h3>How large does a real cache get?</h3>
<p>In a real model a key is many numbers, often thousands. Take a model with 32 layers. In each layer it keeps 4,096 numbers for the key of a word and 4,096 for the value, with 2 bytes for each number. One word then takes about half a megabyte. A text of 4,000 words takes about 2 gigabytes.</p>
<p>The model itself needs room in the same memory. So a long text can fill the GPU’s memory, and a program has to know before it starts how many words fit.</p>
<p>The longest text that a model can work with is called its <strong>context length</strong>. The size of the KV cache is one reason why a program may set it lower.</p>
<p class="takeaway"><strong>Remember:</strong> each word adds a key and a value in every layer, so the KV cache grows with the length of the text.</p>`,
  tryIt: 'Give the model a third layer: write <code>(3, 3, 2)</code> in line 11 and <code>keep[3, 2]</code> in line 16. How many bytes does each word add now?',
  fix: {
    goal: 'The KV cache of this model may take 512 bytes, the number in <code>room</code>. The model has 4 layers. In each layer it keeps 8 numbers for each word: 4 for the key and 4 for the value. The program works out how many words fit, but Output shows <code>16 [2048]</code>, so the cache takes four times its room. Change one line, so that the cache fits and is full.',
    program: mend, wanted: '4 [512]',
    hints: ['Line 14 should work out the bytes of one word. Compare it with the layers, the numbers in each layer, and the 4 bytes of each number. Does your line count each of them once?', 'One word needs a key and a value in every layer. That is <code>layers</code> times <code>size</code> numbers, and each number takes 4 bytes.'],
    refuse: source => others(source) ? '' : 'Change only the line that works out the bytes of one word, and leave the other lines as they were.',
    solution: [['word = size * 4', 'word = layers * size * 4']],
    again: {find: /^layers = 4$/m, put: 'layers = 2', wanted: '8 [512]', words: 'The number of words is right for this model, but not for a model with 2 layers. Let the program work out <code>word</code> from <code>layers</code>.'},
    pass: 'One word now counts in all four layers: 4 × 8 × 4 is 128 bytes. So 4 words fill the 512 bytes, and no more.',
  },
  done: 'You can work out how many bytes each word adds to a KV cache, and how many words fit.',
};
