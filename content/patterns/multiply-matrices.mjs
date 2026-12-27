// SPDX-License-Identifier: MIT
import {matrixPicture} from '../threads.mjs';
const GOT = [4, 6, 7, 3];
const map = {arrays: [{name: 'a', values: [1, 2, 3, 1]}, {name: 'b', values: [2, 0, 1, 3]}, {name: 'out', values: [0, 0, 0, 0]}], threads: 4, group: 'one block'};
// The picture works out one place with other numbers, so that the answer stays open.
const product = matrixPicture([{name: 'a', rows: [[2, 1], [0, 3]], marks: [[0, 0, 'is-read'], [0, 1, 'is-read']]}, {name: 'b', rows: [[4, 1], [2, 5]], marks: [[0, 0, 'is-read'], [1, 0, 'is-read']]}, {name: 'out', rows: [[10, '?'], ['?', '?']], marks: [[0, 0, 'is-new']]}],
  ['×', '='], 'out[0, 0] is 2 × 4 + 1 × 2 = 10',
  'Three matrices with two rows and two columns: a with 2, 1 and 0, 3, then b with 4, 1 and 2, 5, then out. Row 0 of a and column 0 of b are marked. They give 10, the number in row 0 and column 0 of out.');
export default {
  id: 'multiply-matrices', title: 'Multiply two matrices',
  objective: 'Let each thread work out one number of a matrix product.',
  topics: ['matrix multiplication'],
  intro: `<p>A matrix is a table of numbers in rows and columns. In NumPy, <code>a[r, c]</code> is the number of <code>a</code> in row <code>r</code> and column <code>c</code>. Both numbers start at 0.</p>
<p>The product of the matrices <code>a</code> and <code>b</code> is a new matrix. Its number in row <code>r</code> and column <code>c</code> comes from row <code>r</code> of <code>a</code> and column <code>c</code> of <code>b</code>. Multiply them in pairs, then add the products.</p>
<ul>
<li>Lines 7 and 8: thread <code>i</code> works out its row and column. <code>i // 2</code> divides and drops the remainder, and <code>i % 2</code> is the remainder.</li>
<li>Lines 10 and 11 multiply the pairs and add them up.</li>
</ul>
<figure class="intro-picture">${product}
<figcaption>Row 0 of a and column 0 of b give the number in row 0 and column 0 of out.</figcaption></figure>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def mul(a, b, out):
    i = cuda.grid(1)
    r = i // 2
    c = i % 2
    s = 0
    for k in range(2):
        s += a[r, k] * b[k, c]
    out[r, c] = s

a = np.array([[1, 2], [3, 1]])
b = np.array([[2, 0], [1, 3]])
a = cuda.to_device(a)
b = cuda.to_device(b)
zeros = np.zeros((2, 2), np.int64)
out = cuda.to_device(zeros)
mul[1, 4](a, b, out)
print(out.copy_to_host())
`, look: [[7, 12], [14, 15]],
  question: 'Four threads multiply the matrices <code>a</code> and <code>b</code>. What will Output show?',
  choices: {A: '[[2 0]\n [3 3]]', B: '[[4 6]\n [7 3]]', C: '[[ 2  4]\n [10  5]]'}, right: 'B',
  why: {
    A: '<strong>Not quite: it is B.</strong> These are the products of the numbers at the same place. A matrix product takes a whole row of <code>a</code> and a whole column of <code>b</code>: 1 × 2 + 2 × 1 is 4.',
    B: '<strong>Yes, B.</strong> Row 0 of <code>a</code> and column 0 of <code>b</code> give 1 × 2 + 2 × 1, which is 4. The other three numbers come the same way.',
    C: '<strong>Not quite: it is B.</strong> This is the product of <code>b</code> and <code>a</code>, in the other order. The kernel takes the rows from <code>a</code> and the columns from <code>b</code>.',
    '': '<strong>The answer is B.</strong> Row 0 of <code>a</code> and column 0 of <code>b</code> give 1 × 2 + 2 × 1, which is 4. The other three numbers come the same way.',
  },
  mapIntro: 'The picture shows each matrix with its rows one after the other: row 0, then row 1. Watch which numbers thread 3 reads.',
  map,
  places: [
    {from: 6, to: 8, hold: ['0 0', '0 1', '1 0', '1 1'], say: 'Each thread works out its row <code>r</code> and its column <code>c</code>. Thread 3 gets row 1 and column 1.'},
    {from: 9, to: 11, hold: GOT, reads: [[3, 'a', 2], [3, 'a', 3], [3, 'b', 1], [3, 'b', 3]], say: 'Each thread multiplies its row of <code>a</code> with its column of <code>b</code>, in pairs, and adds. Thread 3 works out 3 × 0 + 1 × 3, which is 3.'},
    {from: 12, to: 12, hold: GOT, stores: [0, 1, 2, 3].map(i => [i, 'out', i]), arrays: {out: GOT}, say: 'Each thread stores its sum at its row and column of <code>out</code>.'},
    {from: 21, to: 21, arrays: {out: GOT}, say: 'Output shows the matrix <code>out</code>, one row on each line.'},
  ],
  after: `<h3>Why one thread for each number of the product?</h3>
<p>Each number of <code>out</code> needs a whole row and a whole column. But no number needs another number of <code>out</code>. So all threads can work at the same time, and none of them waits. This is why <strong>matrix multiplication</strong> suits a GPU.</p>
<p>Each number of <code>a</code> is read by two threads here. In a large matrix, many threads read the same numbers again and again. Later chapters show how a block can keep them in shared memory.</p>
<p class="takeaway"><strong>Remember:</strong> the number in row <code>r</code> and column <code>c</code> of a product comes from row <code>r</code> of the first matrix and column <code>c</code> of the second.</p>`,
  tryIt: 'Change <code>b</code> to <code>[[1, 0], [0, 1]]</code>. What do you see in <code>out</code>, and why?',
  fix: {
    goal: 'Three bags hold apples and pears. In <code>n</code>, row <code>r</code> is bag <code>r</code>: column 0 counts its apples, and column 1 its pears. In <code>p</code>, row 0 holds the price of an apple at shop 0 and shop 1, and row 1 the price of a pear. Output should show what each bag costs at each shop. Change one line.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def bill(n, p, out):
    i = cuda.grid(1)
    r = i // 2
    c = i % 2
    s = 0
    for k in range(2):
        s += n[r, k] * p[c, k]
    out[r, c] = s

n = np.array([
  [2, 1], [0, 3], [1, 1]
])
p = np.array([[3, 4], [5, 2]])
n = cuda.to_device(n)
p = cuda.to_device(p)
zeros = np.zeros((3, 2), np.int64)
out = cuda.to_device(zeros)
bill[1, 6](n, p, out)
print(out.copy_to_host())
`, wanted: '[[11 10]\n [15  6]\n [ 8  6]]',
    hints: ['Work out by hand what bag 0 costs at shop 0: 2 apples and 1 pear. Which two prices do you use, and which two does the kernel use?', 'In <code>p</code>, the row is the fruit and the column is the shop. Which of the two numbers of <code>p</code> should be <code>k</code>?'],
    solution: [['p[c, k]', 'p[k, c]']],
    again: {find: /\[2, 1\], \[0, 3\], \[1, 1\]/, put: '[1, 2], [3, 0], [2, 2]', wanted: '[[13  8]\n [ 9 12]\n [16 12]]', words: 'Output shows the wanted prices, but the program is wrong for other bags. Let each thread work out its own bag and shop.'},
    pass: 'Each thread now takes the row of its bag from <code>n</code> and the column of its shop from <code>p</code>.',
  },
  done: 'You can let each thread work out one number of a matrix product.',
};
