// SPDX-License-Identifier: MIT
import {threadsPicture} from '../threads.mjs';
const map = {arrays: [{name: 'v', values: [10, 20, 30, 40]}, {name: 'out', values: [0]}], threads: 4, group: 'one block'};
const E = ['3', '7', '20', '1'], M = ['1', '5', '19', '1'], all = [0, 1, 2, 3];
const program = (three, slip) => `import math
from numba import cuda
import numpy as np

@cuda.jit
def look(q, k, v, t, out):
    j = cuda.grid(1)
    a = q[0] * k[j, 0]
    b = q[1] * k[j, 1]
${three ? `    c = q[2] * k[j, ${slip ? 1 : 2}]\n    e = math.exp(a + b + c)` : '    e = math.exp(a + b)'}
    cuda.atomic.add(t, 0, e)
    cuda.syncthreads()
    m = e / t[0] * v[j]
    cuda.atomic.add(out, 0, m)

`;
const data = (query, keys, vals) => `query = ${query}
keys = [${keys[0]}, ${keys[1]},
        ${keys[2]}, ${keys[3]}]
vals = ${vals}
q = np.array(query, np.float32)
k = np.array(keys, np.float32)
v = np.array(vals, np.float32)
q = cuda.to_device(q)
k = cuda.to_device(k)
v = cuda.to_device(v)
one = np.zeros(1, np.float32)
t = cuda.to_device(one)
out = cuda.to_device(one)
look[1, 4](q, k, v, t, out)
print(out.copy_to_host().round(1))
`;
export default {
  id: 'look-at-others', title: 'One word looks at the others',
  objective: 'Let one word score the other words, and give it a mix of what they pass on.',
  topics: ['attention', 'query', 'key', 'value'],
  intro: `<p>In a language model each word is a few numbers. Here one word looks at four words. It has a <strong>query</strong>, <code>q</code>: two numbers for what it looks for. Each of the four words has a <strong>key</strong>, two numbers for what it offers, and a <strong>value</strong>, one number that it passes on.</p>
<ul>
<li>Lines 8 and 9: thread j multiplies the query and the key of word j, number by number. The two results added are the score of word j. A key that fits the query gets a high score.</li>
<li>Lines 10 to 12: softmax turns the scores into probabilities. Each thread takes <code>math.exp</code> of its score and adds the result to the total <code>t</code>. The scores are small here, so <code>math.exp</code> cannot give a number that is too large.</li>
<li>Lines 13 and 14: each thread divides its result by the total, which gives the probability of its word. Then it adds the product of that probability and the value to <code>out</code>.</li>
</ul>
<figure class="intro-picture">${threadsPicture(map, {}, 'The GPU’s memory holds the values v of four words, 10, 20, 30 and 40, and a place out. Below them are four threads of one block.')}
<figcaption>Thread j works for word j. The query is [1, 2], and the keys are [1, 0], [0, 1], [1, 1] and [0, 0].</figcaption></figure>`,
  program: program(false) + data('[1, 2]', ['[1, 0]', '[0, 1]', '[1, 1]', '[0, 0]'], '[10, 20, 30, 40]'),
  look: [[8, 14]],
  question: 'The word gets one number in <code>out</code>. What will Output show?',
  choices: {A: '[26.2]', B: '[25.]', C: '[30.]'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> The scores are 1, 2, 3 and 0, so the probabilities are 0.09, 0.24, 0.64 and 0.03. Each word passes on that part of its value: 0.9 + 4.7 + 19.3 + 1.3 is 26.2.',
    B: '<strong>Not quite: it is A.</strong> 25 is the mean of the four values, as if every word had the same probability. But word 2 has the highest score, so its value 30 counts most.',
    C: '<strong>Not quite: it is A.</strong> Word 2 has the highest score, so its value 30 counts most. But the other words get a probability too, and pass on a part of their values.',
    '': '<strong>The answer is A.</strong> The scores are 1, 2, 3 and 0, so the probabilities are 0.09, 0.24, 0.64 and 0.03. Each word passes on that part of its value: 0.9 + 4.7 + 19.3 + 1.3 is 26.2.',
  },
  mapIntro: 'Watch what each thread holds, and what the word gets in <code>out</code>. The picture rounds every number to a whole number.',
  map,
  places: [
    {from: 7, to: 7, hold: all, say: 'Each thread gets its number <code>j</code>. Thread j works on word j.'},
    {from: 8, to: 9, hold: [1, 2, 3, 0], say: 'Each thread multiplies the query and the key of its word, number by number. Word 2 has the key [1, 1], so it gets 1 × 1 and 2 × 1, and its score is 1 + 2 = 3.'},
    {from: 10, to: 10, hold: E, say: 'Each thread adds the two results, which gives the score of its word, and takes <code>math.exp</code> of it. The scores 1, 2, 3 and 0 give about 2.7, 7.4, 20.1 and 1.'},
    {from: 11, to: 11, hold: E, say: 'Each thread adds its result to the total <code>t</code>, which is not in the picture. The four results add up to about 31.2.'},
    {from: 12, to: 12, hold: E, say: 'The barrier: each thread waits until every thread of the block has added its result. Now the total is whole.'},
    {from: 13, to: 13, hold: M, reads: all.map(j => [j, 'v', j]), say: 'Each thread divides its result by the total, which gives the probability of its word, and multiplies it by the value. Word 2 has the probability 0.64, and 0.64 × 30 is about 19.3.'},
    {from: 14, to: 14, hold: M, stores: all.map(j => [j, 'out', 0]), arrays: {out: ['26']}, say: 'Each thread adds its part to <code>out</code>: 0.9 + 4.7 + 19.3 + 1.3 is 26.2.'},
    {from: 30, to: 30, arrays: {out: ['26']}, say: 'Output shows what the word got from the four words.'},
  ],
  after: `<h3>What did the word get?</h3>
<p>The word got a mix of the four values. Each word passed on a part of its value, as large as its probability. The word whose key fits the query best gave the most, but every word gave some.</p>
<p>In a language model, queries, keys and values hold many numbers, and every word looks at the words before it in this way. This is called <strong>attention</strong>.</p>
<p class="takeaway"><strong>Remember:</strong> in attention a word scores each key against its query, turns the scores into probabilities with softmax, and mixes the values with them.</p>`,
  tryIt: 'Make the query <code>[0, 0]</code>. What does the word get now?',
  fix: {
    goal: 'Here queries and keys have three numbers each. A word looks at four words. Output should show <code>[19.8]</code>, the mix of their values, but it shows <code>[17.2]</code>. Change one line of the kernel.',
    program: program(true, true) + data('[1, 0, 1]', ['[1, 0, 0]', '[0, 1, 1]', '[1, 0, 1]', '[0, 0, 0]'], '[5, 15, 25, 35]'),
    wanted: '[19.8]',
    hints: ['The score multiplies the query and the key number by number. Which number of the key meets the third number of the query?', 'The third number of the query, <code>q[2]</code>, belongs with the third number of the key of word j.'],
    solution: [['    c = q[2] * k[j, 1]', '    c = q[2] * k[j, 2]']],
    again: {find: /query = \[1, 0, 1\]/, put: 'query = [2, 1, 3]', wanted: '[21.8]', words: 'The mix is right for this query, but not for other ones. Each number of the query should meet the same number of the key.'},
    pass: 'Each number of the query now meets the same number of the key, so each score says how well the key fits the query.',
  },
  done: 'You can let one word look at the others, as attention does.',
};
