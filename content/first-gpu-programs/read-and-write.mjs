// SPDX-License-Identifier: MIT
const doubled = [10, 12, 14, 16], empty = ['', '', '', ''], arrays = ['values', 'python', 'a', 'out'], all = [...arrays, 'gpu-code'];
export default {
  id: 'read-and-write', title: 'Read one array and write another',
  objective: 'Read numbers from one array and store answers in another.',
  intro: `<p>A kernel, the function that runs on the GPU, can use more than one array. This kernel reads from the array <code>a</code> and stores its answers in the array <code>out</code>.</p>
<figure class="intro-picture"><svg class="gpu-map" viewBox="0 0 320 140" role="img" aria-label="Four threads with the numbers 0 to 3. Each thread reads one place of the array a and stores in the same place of the array out. The array a holds 5, 6, 7 and 8, and out is still empty."><defs><marker id="intro-tip" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.2" markerHeight="4.2" orient="auto"><path d="M0 0L10 5L0 10z"/></marker></defs><text class="c" x="90" y="21" text-anchor="end">a</text><g class="cell"><rect x="101" y="2" width="34" height="28"/><text x="118" y="21" text-anchor="middle">5</text></g><g class="cell"><rect x="135" y="2" width="34" height="28"/><text x="152" y="21" text-anchor="middle">6</text></g><g class="cell"><rect x="169" y="2" width="34" height="28"/><text x="186" y="21" text-anchor="middle">7</text></g><g class="cell"><rect x="203" y="2" width="34" height="28"/><text x="220" y="21" text-anchor="middle">8</text></g><text class="s" x="90" y="75" text-anchor="end">threads</text><path class="move is-on" d="M118 33V53" marker-end="url(#intro-tip)"/><circle cx="118" cy="70" r="13"/><text class="number" x="118" y="75">0</text><path class="move is-on" d="M118 86V106" marker-end="url(#intro-tip)"/><path class="move is-on" d="M152 33V53" marker-end="url(#intro-tip)"/><circle cx="152" cy="70" r="13"/><text class="number" x="152" y="75">1</text><path class="move is-on" d="M152 86V106" marker-end="url(#intro-tip)"/><path class="move is-on" d="M186 33V53" marker-end="url(#intro-tip)"/><circle cx="186" cy="70" r="13"/><text class="number" x="186" y="75">2</text><path class="move is-on" d="M186 86V106" marker-end="url(#intro-tip)"/><path class="move is-on" d="M220 33V53" marker-end="url(#intro-tip)"/><circle cx="220" cy="70" r="13"/><text class="number" x="220" y="75">3</text><path class="move is-on" d="M220 86V106" marker-end="url(#intro-tip)"/><text class="c" x="90" y="129" text-anchor="end">out</text><g class="cell"><rect x="101" y="110" width="34" height="28"/><text x="118" y="129" text-anchor="middle"></text></g><g class="cell"><rect x="135" y="110" width="34" height="28"/><text x="152" y="129" text-anchor="middle"></text></g><g class="cell"><rect x="169" y="110" width="34" height="28"/><text x="186" y="129" text-anchor="middle"></text></g><g class="cell"><rect x="203" y="110" width="34" height="28"/><text x="220" y="129" text-anchor="middle"></text></g></svg>
<figcaption>Each thread, one run of the kernel, reads one place of <code>a</code> and stores in the same place of <code>out</code>.</figcaption></figure>
<ul>
<li>Line 12 makes a new array in the GPU’s memory, with as many places as <code>a</code>. Nothing is copied to it, because the kernel fills it.</li>
<li>Line 13 gives both arrays to the kernel.</li>
</ul>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def twice(a, out):
    i = cuda.grid(1)
    if i < out.size:
        out[i] = 2 * a[i]

numbers = np.array([5, 6, 7, 8])
a = cuda.to_device(numbers)
out = cuda.device_array_like(a)
twice[1, 4](a, out)
print(out.copy_to_host())
print(a.copy_to_host())
`, look: [[8, 8], [12, 13]],
  question: 'The program prints <code>out</code> first and <code>a</code> second. What will Output show?',
  choices: {A: '[10 12 14 16]\n[10 12 14 16]', B: '[10 12 14 16]\n[5 6 7 8]', C: '[5 6 7 8]\n[10 12 14 16]'}, right: 'B',
  why: {
    A: '<strong>Not quite: it is B.</strong> Line 8 only reads <code>a</code>. Reading does not change an array, so <code>a</code> still holds 5, 6, 7 and 8.',
    B: '<strong>Yes, B.</strong> Line 8 stores the doubled numbers in <code>out</code>. It only reads <code>a</code>, so <code>a</code> does not change.',
    C: '<strong>Not quite: it is B.</strong> The array on the left of the equals sign gets the new value. In line 8 that is <code>out</code>, and <code>a</code> is only read.',
    '': '<strong>The answer is B.</strong> Line 8 stores the doubled numbers in <code>out</code>. It only reads <code>a</code>, so <code>a</code> does not change.',
  },
  mapIntro: 'The GPU’s memory holds two arrays. Watch what each thread does with them.',
  map: {kernel: 'twice', threads: 4, reads: [5, 6, 7, 8], host: 'numbers'},
  places: [
    {from: 11, to: 11, show: ['values', 'python', 'a', 'to-gpu'], mark: ['a'], out: empty, say: 'The four numbers are copied to the GPU’s memory. This array is called <code>a</code>.'},
    {from: 12, to: 12, show: arrays, mark: ['out'], out: empty, say: 'This line makes room for four more numbers in the GPU’s memory. Nothing is copied. The program must not read <code>out</code> before the kernel has filled it.'},
    {from: 13, to: 13, show: [...all, 'threads'], mark: ['gpu-code', 'busy'], out: empty, say: 'The code of <code>twice</code> goes to the GPU, and one block with four threads starts.'},
    {from: 8, to: 8, more: true, show: [...all, 'threads', 'read'], mark: ['busy', 'threads', 'a'], numbers: true, out: empty, say: 'First, each thread reads the number in its own place of <code>a</code>. Thread 0 reads 5, and thread 3 reads 8.'},
    {from: 8, to: 8, show: [...all, 'threads', 'store'], mark: ['busy', 'threads', 'out-values'], numbers: true, out: doubled, say: 'Then each thread doubles its number and stores the answer in the same place of <code>out</code>. The array <code>a</code> has not changed.'},
    {from: 14, to: 15, show: [...all, 'copy', 'to-cpu'], mark: ['copy', 'copy-values'], out: doubled, say: 'Line 14 copies the array <code>out</code> to the CPU’s memory and prints it. Line 15 does the same with <code>a</code>.'},
  ],
  after: `<h3>Why not store in the same array?</h3>
<p>A kernel can store its answers in the array that it reads. That is safe when each thread reads and stores only in its own place.</p>
<p>Often a thread needs a number from another thread’s place. Then one array is not safe. The other thread may have stored its answer there already, and nobody can say which thread is first. With two arrays, all threads read the old numbers, whichever thread is first.</p>
<p class="takeaway"><strong>Remember:</strong> when threads read each other’s places, read from one array and store in another.</p>`,
  tryIt: 'Change <code>2 * a[i]</code> on line 8 to <code>a[i] * a[i]</code>. Decide first what the two lines of Output will be, then run the program.',
  fix: {
    goal: 'This program should store the numbers in <code>out</code> in the opposite order. Now it stores them in the same order. Change one line, so that each thread reads the right place of <code>a</code>.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def turn(a, out):
    i = cuda.grid(1)
    if i < out.size:
        out[i] = a[i]

numbers = np.array([5, 6, 7, 8])
a = cuda.to_device(numbers)
out = cuda.device_array_like(a)
turn[1, 4](a, out)
print(out.copy_to_host())
`, wanted: '[8 7 6 5]',
    hints: ['Thread 0 stores in the first place of <code>out</code>. Which place of <code>a</code> holds the number that belongs there?', 'Thread 0 needs place 3 of <code>a</code>, thread 1 needs place 2, and thread 3 needs place 0. Which calculation with <code>i</code> gives these places?'],
    solution: [['        out[i] = a[i]', '        out[i] = a[3 - i]']],
    refuse(source) {
      return /\ba\[\s*4\s*-\s*i\s*\]/.test(source) ? 'Thread 0 reads place 4 of <code>a</code> now, but the last place is place 3.' : '';
    },
    again: {find: /\[5, 6, 7, 8\]/, put: '[1, 2, 9, 4]', wanted: '[4 9 2 1]', words: 'Output shows the wanted text, but the program does not turn other numbers around. The page put other numbers on line 10, and Output was wrong.'},
    pass: 'Each thread reads one place and stores in another. All threads read the old numbers, because no thread stores in <code>a</code>.',
  },
  done: 'Your kernel reads one array and stores its answers in another.',
};
