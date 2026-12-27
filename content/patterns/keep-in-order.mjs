// SPDX-License-Identifier: MIT
import {rowsPicture} from '../threads.mjs';
const A = [72, 35, 50, 18, 91], GOT = [72, 50, 91, -1, -1], NONE = Array(5).fill(-1);
const map = {arrays: [{name: 'a', values: A}, {name: 'out', values: NONE}], threads: 5, group: 'one block'};
// The picture marks the values to keep, with other numbers, and leaves their places open.
const kept = rowsPicture([{name: 'values', values: [40, 75, 20, 90, 60]}, {name: 'kept before', values: ['', 0, '', 1, 2]}],
  {marks: [[0, 1, 'is-read'], [0, 3, 'is-read'], [0, 4, 'is-read']]},
  'Five values: 40, 75, 20, 90 and 60. The three values of 50 or more are marked: 75, 90 and 60. Below them stands how many marked values come before each one: 0, 1 and 2.');
export default {
  id: 'keep-in-order', title: 'Keep some values, in order',
  objective: 'Keep the values that pass a test, without gaps and in their order.',
  topics: ['compaction'],
  intro: `<p>Often a program keeps only some values, such as the scores of 50 or more. The kept values should stand side by side, with no gaps, and in the order that they had.</p>
<p>A kept value gets its place from a count: how many kept values come before it. The first kept value has none before it, so it goes to place 0.</p>
<ul>
<li>Lines 9 to 11: each thread with a kept value counts the kept values at the places before its own. The count is <code>p</code>.</li>
<li>Lines 16 and 17 fill <code>out</code> with the mark -1. A place that still shows -1 got no value.</li>
</ul>
<figure class="intro-picture">${kept}
<figcaption>Each kept value goes to the place that its count gives.</figcaption></figure>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def keep(a, out):
    i = cuda.grid(1)
    if a[i] >= 50:
        p = 0
        for j in range(i):
            if a[j] >= 50:
                p += 1
        out[p] = a[i]

a = np.array([72, 35, 50, 18, 91])
a = cuda.to_device(a)
marks = np.full(5, -1)
out = cuda.to_device(marks)
keep[1, 5](a, out)
print(out.copy_to_host())
`, look: [[7, 12], [14, 14]],
  question: 'The program keeps the values of 50 or more. What will Output show?',
  choices: {A: '[72 -1 50 -1 91]', B: '[72 50 91 -1 -1]', C: '[50 72 91 -1 -1]'}, right: 'B',
  why: {
    A: '<strong>Not quite: it is B.</strong> A kept value does not stay at its own place. It goes to the place that its count gives, so the kept values stand side by side.',
    B: '<strong>Yes, B.</strong> 72 has no kept value before it, 50 has one, and 91 has two. So they go to places 0, 1 and 2.',
    C: '<strong>Not quite: it is B.</strong> The program does not sort the values. They keep the order that they had in <code>a</code>.',
    '': '<strong>The answer is B.</strong> 72 has no kept value before it, 50 has one, and 91 has two. So they go to places 0, 1 and 2.',
  },
  mapIntro: 'Watch which threads keep their value, and where each kept value goes.',
  map,
  places: [
    {from: 16, to: 17, say: 'Every place of <code>out</code> starts with the mark -1.'},
    {from: 6, to: 7, hold: A, reads: A.map((_, i) => [i, 'a', i]), say: 'Each thread reads its own value. Threads 1 and 3 have values under 50, so they do nothing more.'},
    {from: 8, to: 11, hold: [0, '', 1, '', 2], reads: [[2, 'a', 0], [2, 'a', 1], [4, 'a', 0], [4, 'a', 1], [4, 'a', 2], [4, 'a', 3]], say: 'Each kept thread reads the values before its own place, and counts those of 50 or more. Thread 0 has no place before it, so its count <code>p</code> is 0.'},
    {from: 12, to: 12, hold: [0, '', 1, '', 2], stores: [[0, 'out', 0], [2, 'out', 1], [4, 'out', 2]], arrays: {out: GOT}, say: 'Each kept thread stores its value at place <code>p</code>. No two threads have the same count, so no place is used twice.'},
    {from: 19, to: 19, arrays: {out: GOT}, say: 'Output shows the three kept values in their order. The last two places still hold the mark.'},
  ],
  after: `<h3>Why count, and not take the next free place?</h3>
<p>A program could keep one count of the places used so far. The call <code>cuda.atomic.add</code> adds 1 to such a count for one thread after the other, so each kept thread gets a free place. But the places then go to the threads in the order that they get there, and on a real GPU that order can change from run to run.</p>
<p>A count gives each kept value the same place in every run. But each thread counts from the start again, and with a million values that is a lot of reading.</p>
<p>Running totals give the same places with less work. A running total holds the sum of all values up to its place. Write 1 for each value to keep and 0 for the others. At a kept value, the running total minus 1 is its place.</p>
<p>Keeping some of the values without gaps is called <strong>compaction</strong>.</p>
<p class="takeaway"><strong>Remember:</strong> a kept value goes to the place that says how many kept values come before it.</p>`,
  tryIt: 'Change <code>a[i] &gt;= 50</code> and <code>a[j] &gt;= 50</code> to <code>&lt; 50</code>. Which values are kept now, and where?',
  fix: {
    goal: 'A runner wrote down the times of six laps, in seconds. The program should keep the laps under 60 seconds, in their order: [58 55 57 -1 -1 -1]. Each kept time stands one place too far to the right. Change one line.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def fast(t, out):
    i = cuda.grid(1)
    if t[i] < 60:
        p = 0
        for j in range(i + 1):
            if t[j] < 60:
                p += 1
        out[p] = t[i]

laps = np.array([
  58, 63, 55, 61, 57, 66
])
t = cuda.to_device(laps)
marks = np.full(6, -1)
out = cuda.to_device(marks)
fast[1, 6](t, out)
print(out.copy_to_host())
`, wanted: '[58 55 57 -1 -1 -1]',
    hints: ['The first fast lap is 58 seconds, and no fast lap comes before it. Which count <code>p</code> should its thread get, and which does it get?', 'Which values of <code>j</code> does the loop give to thread 0? Should a thread count its own lap?'],
    solution: [['range(i + 1)', 'range(i)']],
    again: {find: /58, 63, 55, 61, 57, 66/, put: '61, 59, 64, 52, 60, 58', wanted: '[59 52 58 -1 -1 -1]', words: 'Output shows the wanted laps, but the program is wrong for other times. Let each thread count the fast laps before its own.'},
    pass: 'Each thread now counts only the fast laps before its own, so the first fast lap goes to place 0.',
  },
  done: 'You can keep the values that pass a test, side by side and in their order.',
};
