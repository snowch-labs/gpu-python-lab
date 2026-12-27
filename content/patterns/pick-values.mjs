// SPDX-License-Identifier: MIT
import {threadsPicture} from '../threads.mjs';
const A = [7, 1, 5, 2], AT = [3, 0, 0, 2], GOT = [2, 7, 7, 5];
const map = {arrays: [{name: 'a', values: A}, {name: 'at', values: AT}, {name: 'out', values: [0, 0, 0, 0]}], threads: 4, group: 'one block'}, all = [0, 1, 2, 3];
export default {
  id: 'pick-values', title: 'Pick values by their place',
  objective: 'Let each thread read the place that a second array names.',
  topics: ['gather', 'scatter'],
  // The picture leaves out open, because its values are the question.
  intro: `<p>So far each thread read the place with its own number. Often a program needs other places. Then a second array holds the numbers of the places to read.</p>
<p>In this program the array <code>at</code> holds such numbers. Thread <code>i</code> reads the number <code>at[i]</code>, and then the value of <code>a</code> at that place. This is called picking.</p>
<ul>
<li>Line 7 does both reads, and stores the picked value in the thread’s own place of <code>out</code>.</li>
<li>Line 15 starts one block with four threads.</li>
</ul>
<figure class="intro-picture">${threadsPicture(map, {arrays: {out: ['?', '?', '?', '?']}}, 'The GPU’s memory holds three arrays: a with 7, 1, 5 and 2, at with 3, 0, 0 and 2, and out with four places that are not known yet. Below are four threads in one block.')}
<figcaption>The array at says which place of a each thread reads.</figcaption></figure>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def pick(a, at, out):
    i = cuda.grid(1)
    out[i] = a[at[i]]

a = np.array([7, 1, 5, 2])
at = np.array([3, 0, 0, 2])
a = cuda.to_device(a)
at = cuda.to_device(at)
zeros = np.zeros(4, np.int64)
out = cuda.to_device(zeros)
pick[1, 4](a, at, out)
print(out.copy_to_host())
`, look: [[7, 7], [9, 10]],
  question: 'Four threads pick values from <code>a</code>. What will Output show?',
  choices: {A: '[7 1 5 2]', B: '[5 0 2 7]', C: '[2 7 7 5]'}, right: 'C',
  why: {
    A: '<strong>Not quite: it is C.</strong> No thread reads the place with its own number. Thread 0 reads <code>at[0]</code>, which is 3, so it picks <code>a[3]</code>, which is 2.',
    B: '<strong>Not quite: it is C.</strong> The array <code>at</code> does not say where a value goes. It says where each thread reads, and each thread stores in its own place.',
    C: '<strong>Yes, C.</strong> Thread 0 picks <code>a[3]</code>, threads 1 and 2 both pick <code>a[0]</code>, and thread 3 picks <code>a[2]</code>.',
    '': '<strong>The answer is C.</strong> Thread 0 picks <code>a[3]</code>, threads 1 and 2 both pick <code>a[0]</code>, and thread 3 picks <code>a[2]</code>.',
  },
  mapIntro: 'Watch which places of <code>a</code> each thread reads.',
  map,
  places: [
    {from: 6, to: 6, hold: all, say: 'Each thread gets its own number <code>i</code>, from 0 to 3.'},
    {from: 7, to: 7, hold: AT, reads: all.map(i => [i, 'at', i]), say: 'First each thread reads <code>at[i]</code>. This is the place of <code>a</code> that the thread picks. Threads 1 and 2 both get 0.'},
    {from: 7, to: 7, hold: GOT, reads: AT.map((place, i) => [i, 'a', place]), stores: all.map(i => [i, 'out', i]), arrays: {out: GOT}, say: 'Then each thread reads <code>a</code> at that place, and stores the value in its own place of <code>out</code>. Two threads read <code>a[0]</code>, and both get 7.'},
    {from: 16, to: 16, arrays: {out: GOT}, say: 'Output shows the four picked values.'},
  ],
  after: `<h3>Why may two threads read the same place?</h3>
<p>Reading a place does not change it. So any number of threads can read one place at the same time, and each one gets the same value.</p>
<p>Storing is different. If <code>at</code> said where each thread stores, two threads could store in the same place. Then one of the two values would be lost.</p>
<p>So in picking, the places to read may repeat, and each thread stores in its own place.</p>
<p>Picking is also called a <strong>gather</strong>. Storing at the places that an array names is called a <strong>scatter</strong>.</p>
<p class="takeaway"><strong>Remember:</strong> to pick, a thread reads from the place that an array of place numbers gives, and stores in its own place.</p>`,
  tryIt: 'Change <code>at</code> to <code>[2, 2, 2, 2]</code>. Which value does each thread pick now?',
  fix: {
    goal: 'A canteen has four dishes, and <code>price</code> holds what each dish costs. The array <code>dish</code> says which dish the canteen serves on each of four days. Output should show the price of each day: [ 5  8  5 12]. Change one line.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def cost(dish, price, out):
    i = cuda.grid(1)
    out[i] = price[i]

dish = np.array([2, 0, 2, 1])
price = np.array([8, 12, 5, 9])
dish = cuda.to_device(dish)
price = cuda.to_device(price)
zeros = np.zeros(4, np.int64)
out = cuda.to_device(zeros)
cost[1, 4](dish, price, out)
print(out.copy_to_host())
`, wanted: '[ 5  8  5 12]',
    hints: ['On day 0 the canteen serves dish 2. What does dish 2 cost, and what does Output show for day 0?', 'A thread should read <code>price</code> at the place of its day’s dish. Which array tells a thread that place?'],
    solution: [['out[i] = price[i]', 'out[i] = price[dish[i]]']],
    again: {find: /2, 0, 2, 1/, put: '3, 3, 0, 1', wanted: '[ 9  9  8 12]', words: 'Output shows the wanted prices, but the program is wrong for other days. Let each thread pick the price of its own day’s dish.'},
    pass: 'Each thread reads the number of its day’s dish, and picks the price at that place.',
  },
  done: 'You can let each thread pick a value from a place that another array names.',
};
