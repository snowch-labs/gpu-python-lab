// SPDX-License-Identifier: MIT
import {softmaxSteps} from '../openings.mjs';
const map = {arrays: [{name: 's', values: [90, 89, 90, 87]}, {name: 'p', values: ['?', '?', '?', '?']}], threads: 4, group: 'one block'};
const E = ['inf', 'inf', 'inf', '10³⁷'], P = ['nan', 'nan', 'nan', '0'], all = [0, 1, 2, 3];
export default {
  id: 'no-overflow', title: 'A softmax that does not overflow',
  objective: 'See when softmax gives numbers that are too large, and keep them small.',
  topics: ['overflow', 'NaN'],
  intro: `<p>Softmax turns scores into probabilities. Each thread takes <code>math.exp</code> of the score of its word, and divides the result by the total of all results. Here the four scores are near 90.</p>
${softmaxSteps}
<ul>
<li>Line 8: <code>math.exp(90)</code> is about 1.2·10³⁹, a number with 40 digits.</li>
<li>Line 14: the scores have the type <code>np.float32</code>. The largest number of this type is about 3.4·10³⁸, a number with 39 digits.</li>
</ul>`,
  program: `from numba import cuda
import numpy as np
import math

@cuda.jit
def probs(s, total, p):
    i = cuda.grid(1)
    e = math.exp(s[i])
    cuda.atomic.add(total, 0, e)
    cuda.syncthreads()
    p[i] = e / total[0]

scores = [90, 89, 90, 87]
s = np.array(scores, np.float32)
d = cuda.to_device(s)
one = np.zeros(1, np.float32)
total = cuda.to_device(one)
p = cuda.device_array_like(d)
probs[1, 4](d, total, p)
print(p.copy_to_host().round(2))
`, look: [[8, 8], [14, 14]],
  question: 'Each thread works out the probability of its word. What will Output show?',
  choices: {A: '[nan nan nan  0.]', B: '[0.41 0.15 0.41 0.02]', C: '[inf inf inf  0.]'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> <code>math.exp(90)</code> is too large for the type, so the thread gets <code>inf</code>, short for infinity. The total is <code>inf</code> too, and <code>inf</code> divided by <code>inf</code> is <code>nan</code>, short for “not a number”.',
    B: '<strong>Not quite: it is A.</strong> These would be the right probabilities. But <code>math.exp(90)</code> is too large for the type. The thread gets <code>inf</code>, and <code>inf</code> divided by <code>inf</code> is <code>nan</code>, short for “not a number”.',
    C: '<strong>Not quite: it is A.</strong> Three threads do get <code>inf</code> from <code>math.exp</code>, and so does the total. But line 11 divides <code>inf</code> by <code>inf</code>, and that gives <code>nan</code>, short for “not a number”.',
    '': '<strong>The answer is A.</strong> <code>math.exp(90)</code> is too large for the type, so the thread gets <code>inf</code>, short for infinity. The total is <code>inf</code> too, and <code>inf</code> divided by <code>inf</code> is <code>nan</code>, short for “not a number”.',
  },
  mapIntro: 'Watch what each thread holds. The total is not in the picture, and 6·10³⁷, a 6 with 37 zeros, is written 10³⁷.',
  map,
  places: [
    {from: 7, to: 7, hold: all, say: 'Each thread gets its number <code>i</code>. Thread i works on word i.'},
    {from: 8, to: 8, hold: E, reads: all.map(i => [i, 's', i]), say: 'Three results are too large for <code>np.float32</code>. Such a result becomes <code>inf</code>, short for infinity. <code>math.exp(87)</code> is about 6·10³⁷, which still fits.'},
    {from: 9, to: 9, hold: E, say: 'Each thread adds its result to <code>total</code>. A total with <code>inf</code> in it is <code>inf</code> too.'},
    {from: 10, to: 10, hold: E, say: 'The barrier: each thread waits until every thread of the block has added its result.'},
    {from: 11, to: 11, hold: E, stores: all.map(i => [i, 'p', i]), arrays: {p: P}, say: '<code>inf</code> divided by <code>inf</code> has no answer, so three threads get <code>nan</code>, short for “not a number”. 6·10³⁷ divided by <code>inf</code> is 0.'},
    {from: 20, to: 20, arrays: {p: P}, say: 'Output shows <code>nan</code> where three probabilities should be. No error message says that a number was too large.'},
  ],
  after: `<h3>How does softmax keep its numbers small?</h3>
<p>Subtract the largest score from every score first. Then the largest scores become 0, and <code>math.exp(0)</code> is 1. Every other score becomes less than 0, and gives a result between 0 and 1. Nothing can be too large.</p>
<p>The probabilities stay the same. To subtract the same number from every score divides every result of <code>math.exp</code> by the same number, and their total too.</p>
<p>Here the scores would become 0, -1, 0 and -3, and Output would show <code>[0.41 0.15 0.41 0.02]</code>.</p>
<p class="takeaway"><strong>Remember:</strong> before softmax takes <code>math.exp</code>, subtract the largest score from every score, so that no result can be too large.</p>`,
  tryIt: 'Give the scores and the total the type <code>np.float64</code>, in lines 14 and 16. This type goes up to about 1.8·10³⁰⁸. Does it help? Then try scores near 1000.',
  fix: {
    goal: 'Five words have scores above 100. Lines 8 and 9 find the largest score: <code>cuda.atomic.max(big, 0, s[i])</code> keeps the larger of <code>big[0]</code> and <code>s[i]</code> in <code>big[0]</code>, in one step. Output should show five probabilities, but it shows <code>nan</code>. Change one line of the kernel.',
    program: `from numba import cuda
import numpy as np
import math

@cuda.jit
def probs(s, big, total, p):
    i = cuda.grid(1)
    cuda.atomic.max(big, 0, s[i])
    cuda.syncthreads()
    e = math.exp(s[i])
    cuda.atomic.add(total, 0, e)
    cuda.syncthreads()
    p[i] = e / total[0]

scores = [120, 118, 121, 119, 121]
s = np.array(scores, np.float32)
d = cuda.to_device(s)
big = cuda.to_device(s[:1])
one = np.zeros(1, np.float32)
total = cuda.to_device(one)
p = cuda.device_array_like(d)
probs[1, 5](d, big, total, p)
print(p.copy_to_host().round(2))
`, wanted: '[0.14 0.02 0.39 0.05 0.39]',
    hints: ['After line 9, <code>big[0]</code> holds the largest score. Which line should use it?', 'Take <code>math.exp</code> of the score minus the largest score.'],
    solution: [['    e = math.exp(s[i])', '    e = math.exp(s[i] - big[0])']],
    again: {find: /scores = \[120, 118, 121, 119, 121\]/, put: 'scores = [300, 302, 299, 302, 301]', wanted: '[0.05 0.39 0.02 0.39 0.14]', words: 'The probabilities are right for these scores, but not for other ones. Subtract the largest score that the kernel found, not a number of your own.'},
    // A number from the scores that is not the largest one can pass both runs, but then a score above it stays above 0.
    refuse: source => source.split('\n').some(line => /math\.exp\(.*-/.test(line) && !/big\s*\[\s*0\s*\]/.test(line)) ? 'Subtract the largest score, and that is not the same number for other scores. Subtract <code>big[0]</code>, the largest score that the kernel found.' : '',
    pass: 'Each score is now at most 0 when <code>math.exp</code> takes it, so every result is at most 1. The probabilities are the same as without the subtraction.',
  },
  done: 'You can keep softmax from numbers that are too large for their type.',
};
