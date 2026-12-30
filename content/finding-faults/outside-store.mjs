// SPDX-License-Identifier: MIT
import {threadsPicture} from '../threads.mjs';
const ROOM = Array(6).fill(-1), PUSHED = [-1, -1, 6, 2, 10, 4], all = [0, 1, 2, 3];
const map = {arrays: [{name: 'a', values: [3, 1, 5, 2]}, {name: 'room', values: ROOM, part: {name: 'out', from: 1, count: 4}}], threads: 4, group: 'one block'};
export default {
  id: 'outside-store', title: 'A store beside its array',
  objective: 'Find a kernel that stores a value outside its array.',
  topics: ['out of bounds'],
  intro: `<p>A kernel that stores outside its array can change data that belongs to something else. Often no error message says so. This program leaves some room around the array, so that such a store shows.</p>
<figure class="intro-picture">${threadsPicture(map, {}, 'The GPU’s memory holds the array a with four numbers, and the array room with six places that all hold -1. A frame marks the four middle places of room as the array out. Four threads stand below.')}
<figcaption>The kernel gets the four places in the frame as its array <code>out</code>.</figcaption></figure>
<ul>
<li>Line 13: <code>room[1:5]</code> stands for the places 1 to 4 of <code>room</code>. Nothing is copied, so <code>out[0]</code> and <code>room[1]</code> are the same place.</li>
<li>Line 15 prints the whole room, with one place more on each side.</li>
</ul>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def double(a, out):
    i = cuda.grid(1)
    out[i + 1] = 2 * a[i]

a = np.array([3, 1, 5, 2])
a = cuda.to_device(a)
marks = np.full(6, -1)
room = cuda.to_device(marks)
out = room[1:5]
double[1, 4](a, out)
print(room.copy_to_host())
`, look: [[6, 7], [9, 9], [13, 15]],
  question: 'What will Output show?',
  choices: {A: '[-1  6  2 10  4 -1]', B: '[-1 -1  6  2 10 -1]', C: '[-1 -1  6  2 10  4]'}, right: 'C',
  why: {
    A: '<strong>Not quite: it is C.</strong> That would be right for <code>out[i]</code>. This kernel stores in <code>out[i + 1]</code>, so every result stands one place too far to the right.',
    B: '<strong>Not quite: it is C.</strong> The last thread stores its result too. The place is outside <code>out</code>, but nothing stops the thread.',
    C: '<strong>Yes, C.</strong> Every result stands one place too far to the right. The last thread stores its 4 outside <code>out</code>, in the room behind it.',
    '': '<strong>The answer is C.</strong> Every result stands one place too far to the right. The last thread stores its 4 outside <code>out</code>, in the room behind it.',
  },
  mapIntro: 'Watch the last place of <code>room</code>, to the right of the frame.',
  map,
  places: [
    {from: 11, to: 12, say: 'All six places of <code>room</code> hold the mark -1.'},
    {from: 13, to: 14, say: 'The kernel gets the four places in the frame. It does not know that there is room on both sides.'},
    {from: 6, to: 6, hold: all, say: 'The threads get the numbers 0 to 3.'},
    {from: 7, to: 7, hold: [6, 2, 10, 4], reads: all.map(i => [i, 'a', i]), stores: all.map(i => [i, 'room', i + 2]), arrays: {room: PUSHED}, say: 'Each thread stores one place too far to the right. Thread 3 stores in <code>out[4]</code>, but the last place of <code>out</code> is <code>out[3]</code>.'},
    {from: 15, to: 15, arrays: {room: PUSHED}, say: 'Output shows two faults. The first place of <code>out</code> has no result, and the mark behind <code>out</code> is gone.'},
  ],
  after: `<h3>What happens without the room?</h3>
<p>Then the 4 goes to the place just behind the array. The simulated GPU of this course notices a store so close to the end, and stops the program with an error message. It does not notice every store outside an array: one far from it can go unseen. A real GPU often says nothing, and stores the 4 there. If another array of the program stands in that place, one of its numbers is now wrong.</p>
<p>So print the room on both sides while you test a kernel. When the marks at both ends are still there, no thread stored in the places next to the array.</p>
<p>One mistake leaves both marks as they are. In a kernel <code>out[-1]</code> is the last place of <code>out</code>, as in every Python list. So with <code>out[i - 1]</code> the results stay inside the array, but they stand in the wrong places.</p>
<p>A store or a read outside an array is also called <strong>out of bounds</strong>.</p>
<p class="takeaway"><strong>Remember:</strong> test a kernel with marked places around its array. When a mark is gone, a thread stored outside the array.</p>`,
  tryIt: 'Change <code>out[i + 1]</code> to <code>out[i]</code>. Are the marks at both ends still there?',
  fix: {
    goal: 'This program turns four numbers around, so that the last one comes first. Output should show [-1 40 30 20 10 -1], but one thread stores outside <code>out</code>. Change one line of the kernel.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def turn(a, out):
    i = cuda.grid(1)
    out[4 - i] = a[i]

a = np.array([10, 20, 30, 40])
a = cuda.to_device(a)
marks = np.full(6, -1)
room = cuda.to_device(marks)
out = room[1:5]
turn[1, 4](a, out)
print(room.copy_to_host())
`, wanted: '[-1 40 30 20 10 -1]',
    hints: ['Which mark is gone, the one before <code>out</code> or the one behind it? Which thread stored there?', 'Work out the place for thread 0. The last place of an array with four places has the number 3.'],
    solution: [['out[4 - i] = a[i]', 'out[3 - i] = a[i]']],
    again: {find: /10, 20, 30, 40/, put: '5, 6, 7, 8', wanted: '[-1  8  7  6  5 -1]', words: 'Output shows the wanted numbers, but the program is wrong for other numbers. Let the threads read them from <code>a</code>.'},
    refuse: source => /^out = room\[1:5\]/m.test(source) ? '' : 'The kernel should get the places 1 to 4 of <code>room</code>, as before. Leave this line as it was, and change the line that stores.',
    pass: 'Thread 0 stores in the last place of <code>out</code>, and thread 3 stores in the first one. Both marks are still there.',
  },
  done: 'You can find a store outside an array, with marked places on both sides.',
};
