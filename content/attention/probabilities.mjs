// SPDX-License-Identifier: MIT
import {threadsPicture} from '../threads.mjs';
const map = {arrays: [{name: 's', values: [2, 1, 0, 1]}, {name: 'p', values: ['?', '?', '?', '?']}], threads: 4, group: 'one block'};
const E = ['7.4', '2.7', '1', '2.7'], P = ['.53', '.2', '.07', '.2'], all = [0, 1, 2, 3];
export default {
  id: 'probabilities', title: 'Scores into probabilities',
  objective: 'Turn the scores of a few words into probabilities that add up to 1.',
  topics: ['softmax'],
  intro: `<p>A language model writes text one word at a time. To do that, a word looks at the words before it. It gives each of them a <strong>score</strong>: a larger score means that the word matters more. Here one word gives four words the scores 2, 1, 0 and 1.</p>
<p>Next the scores become <strong>probabilities</strong>. A probability is a number from 0 to 1, and the probabilities of all four words add up to 1. A larger score should get a larger probability.</p>
<ul>
<li>Line 1: <code>math</code> holds Python’s functions for numbers. <code>math.exp(x)</code> gives the number e, about 2.72, to the power x. So <code>math.exp(0)</code> is 1, <code>math.exp(1)</code> is 2.72 and <code>math.exp(2)</code> is about 7.39. For x below 0 the result is between 0 and 1.</li>
<li>Line 9: each thread adds its result to <code>total</code>. No other thread can change the place in between.</li>
<li>Line 10 is a barrier: each thread of the block waits there until all threads of the block have come to this line.</li>
<li>Line 20: <code>round(2)</code> keeps two digits after the point.</li>
</ul>
<figure class="intro-picture">${threadsPicture(map, {}, 'The GPU’s memory holds the scores s, with 2, 1, 0 and 1, and four empty places p for the probabilities. Below it are four threads of one block.')}
<figcaption>Four threads, one for each word. Thread i reads score <code>s[i]</code>.</figcaption></figure>`,
  program: `import math
from numba import cuda
import numpy as np

@cuda.jit
def probs(s, total, p):
    i = cuda.grid(1)
    e = math.exp(s[i])
    cuda.atomic.add(total, 0, e)
    cuda.syncthreads()
    p[i] = e / total[0]

scores = [2, 1, 0, 1]
s = np.array(scores, np.float32)
d = cuda.to_device(s)
one = np.zeros(1, np.float32)
total = cuda.to_device(one)
p = cuda.device_array_like(d)
probs[1, 4](d, total, p)
print(p.copy_to_host().round(2))
`, look: [[8, 11]],
  question: 'Each thread works out the probability of its word. What will Output show?',
  choices: {A: '[0.53 0.2  0.07 0.2 ]', B: '[0.5  0.25 0.   0.25]', C: '[7.39 2.72 1.   2.72]'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> The threads get 7.39, 2.72, 1 and 2.72 from <code>math.exp</code>. These add up to 13.83, and 7.39 divided by 13.83 is 0.53.',
    B: '<strong>Not quite: it is A.</strong> B divides each score by the total of the scores, which is 4. The kernel divides the result of <code>math.exp</code> by the total of those results, 13.83. So word 2 gets 0.07, not 0.',
    C: '<strong>Not quite: it is A.</strong> These are the results of <code>math.exp</code>. Line 11 then divides each of them by their total, 13.83.',
    '': '<strong>The answer is A.</strong> The threads get 7.39, 2.72, 1 and 2.72 from <code>math.exp</code>. These add up to 13.83, and 7.39 divided by 13.83 is 0.53.',
  },
  mapIntro: 'Watch what each thread holds. The total is not in the picture. A thread’s number keeps one digit after the point, and a probability is written without its first 0: .53 stands for 0.53.',
  map,
  places: [
    {from: 7, to: 7, hold: all, say: 'Each thread gets its number <code>i</code>. Thread i works on word i.'},
    {from: 8, to: 8, hold: E, reads: all.map(i => [i, 's', i]), say: 'Each thread reads its score and takes <code>math.exp</code> of it. A larger score gives a larger result, and every result is above 0.'},
    {from: 9, to: 9, hold: E, say: 'Each thread adds its result to <code>total</code>. The four results add up to 13.83.'},
    {from: 10, to: 10, hold: E, say: 'The barrier: each thread waits until every thread of the block has added its result. Now the total is whole.'},
    {from: 11, to: 11, hold: E, stores: all.map(i => [i, 'p', i]), arrays: {p: P}, say: 'Each thread divides its result by the total. Word 0 gets 7.39 divided by 13.83, which is 0.53.'},
    {from: 20, to: 20, arrays: {p: P}, say: 'Output shows the four probabilities. They add up to 1, and the largest score got the largest probability.'},
  ],
  after: `<h3>Why <code>math.exp</code>?</h3>
<p>To divide each score by the total of the scores is not enough. A score of 0 would get no chance at all, and a score below 0 would get a probability below 0.</p>
<p><code>math.exp</code> gives a number above 0 for every score. And each point of score makes a probability 2.72 times as large. Word 0 has one point more than word 1, and 0.53 is about 2.72 times 0.2.</p>
<p>This way of turning scores into probabilities is called <strong>softmax</strong>.</p>
<p class="takeaway"><strong>Remember:</strong> softmax turns scores into probabilities: take <code>math.exp</code> of each score, then divide each result by the total of the results.</p>`,
  tryIt: 'Add 10 to every score: <code>[12, 11, 10, 11]</code>. Do the probabilities change?',
  fix: {
    goal: 'Five words have the scores 1, 3, -1, 2 and 1. This kernel keeps the result for each word in the array <code>e</code>. Output should show five probabilities, but one of them is below 0. Change one line of the kernel.',
    program: `import math
from numba import cuda
import numpy as np

@cuda.jit
def soft(s, e, total, p):
    i = cuda.grid(1)
    e[i] = s[i]
    cuda.atomic.add(total, 0, e[i])
    cuda.syncthreads()
    p[i] = e[i] / total[0]

scores = [1, 3, -1, 2, 1]
s = np.array(scores, np.float32)
d = cuda.to_device(s)
e = cuda.device_array_like(d)
one = np.zeros(1, np.float32)
total = cuda.to_device(one)
p = cuda.device_array_like(d)
soft[1, 5](d, e, total, p)
print(p.copy_to_host().round(2))
`, wanted: '[0.08 0.6  0.01 0.22 0.08]',
    hints: ['A probability is never below 0. What does the kernel keep in <code>e[i]</code> for the score -1?', 'Keep a number that is above 0 for every score, and larger for a larger score. Look in Manuals, under the calls that write and start a kernel.'],
    solution: [['    e[i] = s[i]', '    e[i] = math.exp(s[i])']],
    again: {find: /scores = \[1, 3, -1, 2, 1\]/, put: 'scores = [2, 0, 1, -1, 3]', wanted: '[0.23 0.03 0.09 0.01 0.64]', words: 'The probabilities are right for these scores, but wrong for other ones. Let the threads work them out from the scores.'},
    pass: 'Each score now gives a result above 0, so each probability is above 0, and they still add up to 1.',
  },
  done: 'You can turn scores into probabilities with softmax.',
};
