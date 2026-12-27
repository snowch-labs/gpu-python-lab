// SPDX-License-Identifier: MIT
import {threadsPicture} from '../threads.mjs';

const BASKET = [2, 0, 2, 1], map = {arrays: [{name: 'kinds', values: BASKET}, {name: 'counts', values: [0, 0, 0]}], threads: 4, group: 'one block'};
export default {
  id: 'count-by-kind', title: 'Count without a loss',
  objective: 'Let several threads add to the same place, one after the other.',
  topics: ['atomic', 'histogram'],
  intro: `<p>When several threads add to the same place, counts can get lost. This program counts without a loss. Four pieces of fruit lie in a basket. The array <code>kinds</code> has a number for each piece: 0 is an apple, 1 is a pear and 2 is a plum. The array <code>counts</code> has one place for each kind, in the same order. The four threads are one block. It runs on one SM, short for streaming multiprocessor, a part of the GPU with many cores.</p>
<figure class="intro-picture">${threadsPicture(map, {}, 'Two arrays in the GPU’s memory. The array kinds holds 2, 0, 2 and 1. The array counts has three places that hold 0. Below stand four threads.')}
<figcaption>Each thread looks at one piece of fruit.</figcaption></figure>
<ul>
<li>Line 8 adds 1 to place <code>k</code> of the array <code>counts</code>. The call <code>cuda.atomic.add</code> takes the array, the place, and the number to add. No other thread can change that place until the new number is stored.</li>
</ul>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def count(kinds, counts):
    i = cuda.grid(1)
    k = kinds[i]
    cuda.atomic.add(counts, k, 1)

basket = np.array([2, 0, 2, 1])
kinds = cuda.to_device(basket)
zeros = np.zeros(3, np.int32)
counts = cuda.to_device(zeros)
count[1, 4](kinds, counts)
print(counts.copy_to_host())
`, look: [[6, 8], [10, 10]],
  question: 'What will Output show?',
  choices: {A: '[1 1 1]', B: '[2 0 2]', C: '[1 1 2]'}, right: 'C',
  why: {
    A: '<strong>Not quite: it is C.</strong> Two threads found a plum. The second one adds its 1 after the first one has stored, so no plum is lost.',
    B: '<strong>Not quite: it is C.</strong> These are the first numbers of the basket. The array <code>counts</code> says how often each kind is in the basket: one apple, one pear and two plums.',
    C: '<strong>Yes, C.</strong> There are one apple, one pear and two plums. Both threads that found a plum add to place 2, one after the other.',
    '': '<strong>The answer is C.</strong> There are one apple, one pear and two plums. Both threads that found a plum add to place 2, one after the other.',
  },
  mapIntro: 'Watch the two threads that want the same place.',
  map,
  places: [
    {from: 14, to: 14, say: 'The four numbers of the basket are in the GPU’s memory. Every count is still 0. This line starts four threads.'},
    {from: 6, to: 7, hold: BASKET, reads: BASKET.map((_, i) => [i, 'kinds', i]), say: 'Each thread reads the kind of its own piece. Threads 0 and 2 both hold a 2, because they found a plum.'},
    {from: 8, to: 8, more: true, hold: BASKET, waits: [2], stores: [[0, 'counts', 2], [1, 'counts', 0], [3, 'counts', 1]], arrays: {counts: [1, 1, 1]}, say: 'Three threads add 1, each in another place. Thread 2 wants the same place as thread 0. In this picture thread 0 goes first, so thread 2 waits.'},
    {from: 8, to: 8, hold: BASKET, stores: [[2, 'counts', 2]], arrays: {counts: [1, 1, 2]}, say: 'Now thread 2 adds its 1. It starts from the 1 that thread 0 has stored, so place 2 becomes 2.'},
    {from: 15, to: 15, arrays: {counts: [1, 1, 2]}, say: 'The three counts are copied back to the CPU’s memory: one apple, one pear and two plums.'},
  ],
  after: `<h3>What does atomic mean?</h3>
<p>To add, a thread must read the number, add to it, and store the result. An action is <strong>atomic</strong> when no other thread can come between its parts.</p>
<p>You do not know which thread goes first. For adding whole numbers this makes no difference, because the sum is the same in every order.</p>
<p>Waiting takes time. When many threads add to one single place, they go one by one. When they add to many different places, they rarely wait for each other.</p>
<p>An array that says how often each kind comes, such as <code>counts</code>, is called a <strong>histogram</strong>.</p>
<p class="takeaway"><strong>Remember:</strong> when several threads add to the same place, use <code>cuda.atomic.add</code>.</p>`,
  tryIt: 'Change line 8 to <code>counts[k] += 1</code>. Decide first which of the three counts will be wrong, then run the program.',
  fix: {
    goal: 'Two shops sell cakes. The array <code>s</code> says in which shop each cake was sold, and <code>p</code> holds its price. The program should add up the prices of each shop. The sums should be 15 and 7, but both are too small. Change one line.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def add_up(s, p, sums):
    i = cuda.grid(1)
    k = s[i]
    sums[k] += p[i]

s = np.array([0, 1, 0, 1, 1, 0])
p = np.array([5, 2, 7, 1, 4, 3])
s = cuda.to_device(s)
p = cuda.to_device(p)
zeros = np.zeros(2, np.int64)
sums = cuda.to_device(zeros)
add_up[1, 6](s, p, sums)
print(sums.copy_to_host())
`, wanted: '[15  7]',
    hints: ['Three threads add to the sum of the same shop, and some prices get lost. On which line does that happen?', 'Manuals has a call that adds without a loss, under “Share a place between threads”. It takes the array, the place, and the number to add. Here that number is a price.'],
    solution: [['sums[k] += p[i]', 'cuda.atomic.add(sums, k, p[i])']],
    again: {find: /\[5, 2, 7, 1, 4, 3\]/, put: '[9, 1, 2, 1, 1, 1]', wanted: '[12  3]', words: 'Output shows the wanted sums, but the kernel did not add up all prices. The page put other prices in the list, and Output was wrong.'},
    pass: 'The third number of the call can be any number, so threads can add up prices as well as count.',
    race: 'On a real GPU this program could lose some of the changes. Several threads change the same place with <code>+=</code>. The simulated GPU runs one block after another, so the fault does not show here.',
  },
  done: 'Your threads can count and add up together, and nothing gets lost.',
};
