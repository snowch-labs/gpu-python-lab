// SPDX-License-Identifier: MIT
import {warpPicture} from '../threads.mjs';
const map = {arrays: [{name: 'a', values: [0, 0, 0, 0, 0]}, {name: 'out', values: [0, 0, 0, 0]}], threads: 4, group: 'one warp', lanes: true}, all = [0, 1, 2, 3];
const stored = [10, 20, 30, 40, 0], found = [20, 30, 40, 0];
export default {
  id: 'move-together', title: 'A warp moves together',
  objective: 'Find out how the threads of one warp go through the lines of a kernel.',
  // The picture says what each thread does, and nothing about when. When is the question.
  intro: `<p>An SM cuts a block into warps of up to 32 threads, so a block of up to 32 threads is one warp. Here the four threads are one warp. This lesson asks how the threads of a warp go through the lines of a kernel.</p>
<ul>
<li>Line 7: each thread stores a number in its own place of <code>a</code>.</li>
<li>Line 8: each thread reads the place of the next thread, its neighbour on the right.</li>
</ul>
<figure class="intro-picture">${warpPicture([['stores 10', 'reads a[1]'], ['stores 20', 'reads a[2]'], ['stores 30', 'reads a[3]'], ['stores 40', 'reads a[4]']], 'One SM with many cores. On it runs one warp with four threads. Thread 0 stores 10 and reads a[1]. Thread 1 stores 20 and reads a[2]. Thread 2 stores 30 and reads a[3]. Thread 3 stores 40 and reads a[4].')}
<figcaption>Each circle is a thread. Each small bar is a core. The array <code>a</code> has five places, and place 4 has no thread.</figcaption></figure>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def pass_on(a, out):
    i = cuda.grid(1)
    a[i] = 10 * (i + 1)
    out[i] = a[i + 1]

five = np.zeros(5, np.int32)
four = np.zeros(4, np.int32)
a = cuda.to_device(five)
out = cuda.to_device(four)
pass_on[1, 4](a, out)
print(out.copy_to_host())
`, look: [[6, 8]],
  question: 'Each thread reads the place of its neighbour. What will Output show?',
  choices: {A: '[20 30 40  0]', B: '[0 0 0 0]', C: '[10 20 30 40]'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> The four threads run line 7 at the same time. So all four numbers are stored before any thread reads on line 8. Place 4 has no thread, and still holds 0.',
    B: '<strong>Not quite: it is A.</strong> A thread does not run the whole kernel before the next thread starts. The four threads run line 7 at the same time, so all numbers are stored before line 8.',
    C: '<strong>Not quite: it is A.</strong> Line 8 reads <code>a[i + 1]</code>, the place of the next thread. Thread 0 finds the 20 of thread 1, not its own 10.',
    '': '<strong>The answer is A.</strong> The four threads run line 7 at the same time. So all four numbers are stored before any thread reads on line 8. Place 4 has no thread, and still holds 0.',
  },
  mapIntro: 'Watch when the numbers come into <code>a</code>.',
  map,
  places: [
    {from: 6, to: 6, hold: all, say: 'The four dots stand on the same line. The four threads of the warp get their numbers together.'},
    {from: 7, to: 7, hold: stored.slice(0, 4), stores: all.map(i => [i, 'a', i]), arrays: {a: stored}, say: 'Each thread stores its number in its own place of <code>a</code>. The warp waits until all four have stored. Only then does it go on to line 8.'},
    {from: 8, to: 8, hold: found, reads: all.map(i => [i, 'a', i + 1]), stores: all.map(i => [i, 'out', i]), arrays: {a: stored, out: found}, say: 'Each thread reads the place on its right, and stores what it finds in <code>out</code>. The numbers of line 7 are all there. Thread 3 reads place 4, which still holds the 0 from the start.'},
    {from: 15, to: 15, arrays: {a: stored, out: found}, say: 'The array <code>out</code> is copied back to the CPU’s memory. Each thread found the number of its neighbour.'},
  ],
  after: `<h3>Why are all numbers there before line 8?</h3>
<p>Picture a wait after every line of the kernel. The threads of a warp wait there, until all of them have finished the line. Then the warp goes on to the next line together.</p>
<p>So the order of the lines decides what a thread finds. A number stored on one line is there for every thread of the warp on the next line.</p>
<p>The wait is inside one warp only. Other warps go on by themselves.</p>
<h3>Why warps?</h3>
<p>The threads of a warp run the same line, each with its own numbers. So the SM needs to read and start each line only once for 32 threads.</p>
<p>How many cores an SM has depends on the GPU. An SM can hold more threads than it has cores, because its warps take turns.</p>
<p><a href="https://docs.nvidia.com/cuda/cuda-programming-guide/">NVIDIA’s CUDA programming guide</a></p>
<p>This is how to picture it. Some real GPUs let the threads of a warp go on by themselves. When a result depends on the wait, the program needs a real one, and the chapter “Threads that work together” shows it.</p>
<p class="takeaway"><strong>Remember:</strong> picture a wait after every line, until all threads of the warp have finished it.</p>`,
  tryIt: 'Swap lines 7 and 8, so that each thread reads before it stores. What does each thread find now?',
  fix: {
    goal: 'Each thread squares the number in its place of <code>a</code>, and stores the square in <code>sq</code>. Then it adds its own square and the square of its neighbour on the right. Place 4 of <code>sq</code> has no thread, and stays 0. Output shows only zeros. Move one line.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def pairs(a, sq, out):
    i = cuda.grid(1)
    out[i] = sq[i] + sq[i + 1]
    sq[i] = a[i] * a[i]

a = np.array([1, 2, 3, 4])
a = cuda.to_device(a)
five = np.zeros(5, np.int32)
four = np.zeros(4, np.int32)
sq = cuda.to_device(five)
out = cuda.to_device(four)
pairs[1, 4](a, sq, out)
print(out.copy_to_host())
`, wanted: '[ 5 13 25 16]',
    hints: ['Which line stores the squares, and which line reads them? In which order does the warp run these two lines?', 'Picture the wait after each line. All squares must be in <code>sq</code> before a thread reads the square of its neighbour.'],
    solution: [['    out[i] = sq[i] + sq[i + 1]\n    sq[i] = a[i] * a[i]', '    sq[i] = a[i] * a[i]\n    out[i] = sq[i] + sq[i + 1]']],
    again: {find: /\[1, 2, 3, 4\]/, put: '[2, 1, 5, 3]', wanted: '[ 5 26 34  9]', words: 'Output shows the wanted text, but the kernel did not add the squares. The page put other numbers in the array <code>a</code>, and Output was wrong.'},
    pass: 'All four squares are stored on line 7. So on line 8 every thread finds the square of its neighbour. On a real GPU, this program would also need the real wait of the chapter “Threads that work together”.',
  },
  done: 'You can tell what each thread of a warp finds, line by line.',
};
