// SPDX-License-Identifier: MIT
import {threadsPicture} from '../threads.mjs';

const map = {arrays: [{name: 'total', values: [0]}], threads: 4, group: 'one warp'};
export default {
  id: 'lost-counts', title: 'Four threads, one place',
  objective: 'See what happens when several threads change the same number.',
  topics: ['race condition'],
  intro: `<p>Every thread can have a place of its own in an array. In this program all threads change the same place. The four threads are one warp, so they run each line together.</p>
<figure class="intro-picture">${threadsPicture(map, {}, 'One place in the GPU’s memory, called total. It holds 0. Below it stand four threads.')}
<figcaption>Four threads share one place.</figcaption></figure>
<ul>
<li>Line 10 starts one block with four threads.</li>
<li>Line 6 adds 1 to <code>total[0]</code>. Each thread runs this line once.</li>
</ul>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def count(total):
    total[0] += 1

zero = np.zeros(1, np.int32)
total = cuda.to_device(zero)
count[1, 4](total)
print(total.copy_to_host())
`, look: [[6, 6], [10, 10]],
  question: 'Each of the four threads adds 1. What will Output show?',
  choices: {A: '[4]', B: '[1]', C: '[0]'}, right: 'B',
  why: {
    A: '<strong>Not quite: it is B.</strong> All four threads add 1, but they start from the same 0. So each of them stores a 1, and three counts are lost.',
    B: '<strong>Yes, B.</strong> All four threads read 0 before any of them stores its result. So each of them stores a 1, and three counts are lost.',
    C: '<strong>Not quite: it is B.</strong> The threads change the array on the GPU, and line 11 copies that array back. All four threads start from the same 0, so each of them stores a 1.',
    '': '<strong>The answer is B.</strong> All four threads read 0 before any of them stores its result. So each of them stores a 1, and three counts are lost.',
  },
  mapIntro: 'Watch what each thread holds while line 6 runs.',
  map,
  places: [
    {from: 10, to: 10, say: 'The array <code>total</code> has one place, and it holds 0. This line starts four threads.'},
    {from: 6, to: 6, more: true, hold: [0, 0, 0, 0], reads: [0, 1, 2, 3].map(i => [i, 'total', 0]), say: 'First, each thread reads <code>total[0]</code>. The four threads are one warp, so they read together, and each of them gets 0.'},
    {from: 6, to: 6, more: true, hold: [1, 1, 1, 1], say: 'Next, each thread adds 1 to the number that it holds. Now every thread holds 1. The place in the GPU’s memory still holds 0.'},
    {from: 6, to: 6, hold: [1, 1, 1, 1], stores: [0, 1, 2, 3].map(i => [i, 'total', 0]), arrays: {total: [1]}, say: 'Last, each thread stores its number. All four store a 1 in the same place, so the place holds 1. Three counts are lost.'},
    {from: 11, to: 11, arrays: {total: [1]}, say: 'The array is copied back to the CPU’s memory, and the program prints 1.'},
  ],
  after: `<h3>Why does this happen?</h3>
<p>The line <code>total[0] += 1</code> looks like one action, but it has three parts: read, add and store. Picture a wait after each part, as after each line in “A warp moves together”. Then all four threads read the old number before any new one is stored.</p>
<p>This fault is called a <strong>race condition</strong>, or a race for short. Threads use the same place, at least one of them changes it, and the result depends on the order in which the threads read and store.</p>
<p>The wait after each part is only a picture. On some GPUs the threads of a warp go on by themselves, and threads of other warps or blocks never wait for this one. So on another GPU this program might print 2 or even 4. It is wrong in any case.</p>
<p class="takeaway"><strong>Remember:</strong> when several threads change the same place with <code>+=</code>, some of the changes can get lost.</p>`,
  tryIt: 'Change <code>[1, 4]</code> to <code>[4, 4]</code>, so that 16 threads start. Is any count still lost? The simulated GPU runs the four blocks one after another. A real GPU may run some of them at the same time, so it may show another number.',
  fix: {
    goal: 'This program counts the days that were warmer than 30 degrees. There are four such days, but Output shows 1. The last line adds up all places of <code>hot</code>. Let each thread store its 1 in a place of its own. Change one line.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def find(a, hot):
    i = cuda.grid(1)
    if a[i] > 30:
        hot[0] += 1

days = np.array([
    31, 12, 35, 40, 8, 33
])
a = cuda.to_device(days)
zeros = np.zeros(6, np.int32)
hot = cuda.to_device(zeros)
find[1, 6](a, hot)
print(hot.copy_to_host().sum())
`, wanted: '4',
    hints: ['In the program that you were given, all threads change the same place of <code>hot</code>. Which place is it?', 'The array <code>hot</code> has six places, one for each thread. Which number is different in every thread?'],
    solution: [['hot[0] += 1', 'hot[i] = 1']],
    again: {find: /31, 12, 35, 40, 8, 33/, put: '29, 45, 3, 31, 30, 50', wanted: '3', words: 'Output shows the wanted number, but the kernel did not count. The page put other days in the list, and Output was wrong.'},
    pass: 'No count is lost now. At the end, the CPU adds up the places of <code>hot</code>.',
    race: 'On a real GPU this program could lose some of the changes. Several threads change the same place with <code>+=</code>. The simulated GPU runs one block after another, so the fault does not show here.',
  },
  done: 'You can see when a program loses counts, and why.',
};
