// SPDX-License-Identifier: MIT
import {oneAfterTheOther} from '../openings.mjs';
const BIG = '10⁸', map = {arrays: [{name: 'a', values: [BIG, 2, 2, 2, 2]}, {name: 'out', values: [0]}], threads: 1, group: 'one block'};
export default {
  id: 'small-numbers', title: 'Small numbers beside a large one',
  objective: 'See when a total loses the small numbers, and keep them.',
  topics: ['precision', 'float64'],
  intro: `<p>Rounding is most often too small to matter. But in a long sum it can swallow whole numbers. This kernel adds up one very large number and four small ones.</p>
${oneAfterTheOther}
<ul>
<li>Line 6: the total has the type <code>np.float32</code>. This type keeps about 7 digits.</li>
<li>Line 11: the number 100000000 has 9 digits. The type can store this number exactly, but not every number near it.</li>
<li>Line 16: <code>int</code> prints the total without a decimal point.</li>
</ul>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def add(a, out):
    total = np.float32(0)
    for n in a:
        total += n
    out[0] = total

numbers = [100000000, 2, 2, 2, 2]
a = np.array(numbers, np.float32)
zeros = np.zeros(1, np.float32)
out = cuda.to_device(zeros)
add[1, 1](cuda.to_device(a), out)
print(int(out.copy_to_host()[0]))
`, look: [[6, 8], [11, 12], [16, 16]],
  question: 'One thread adds up the five numbers. What will Output show?',
  choices: {A: '100000008', B: '100000000', C: '100000002'}, right: 'B',
  why: {
    A: '<strong>Not quite: it is B.</strong> That is the exact total. But after each 2 the thread rounds its total, and the nearest number of this type is 100000000 again.',
    B: '<strong>Yes, B.</strong> The thread rounds after each step. Next to 100000000, the nearest larger number of this type is 100000008. A single 2 is too small to get there.',
    C: '<strong>Not quite: it is B.</strong> The type has no number 100000002. After each step the thread rounds, and the nearest number is 100000000 again.',
    '': '<strong>The answer is B.</strong> The thread rounds after each step. Next to 100000000, the nearest larger number of this type is 100000008. A single 2 is too small to get there.',
  },
  mapIntro: 'Watch the total that the thread holds. The picture shows 100000000 as 10⁸, a 1 with 8 zeros.',
  map,
  places: [
    {from: 6, to: 6, hold: [0], say: 'The total starts at 0.'},
    {from: 7, to: 8, hold: [BIG], reads: [[0, 'a', 0]], say: 'The first number goes into the total. The type can store this number exactly.', more: true},
    {from: 7, to: 8, hold: [BIG], reads: [[0, 'a', 1]], say: 'Now the thread adds 2. The type has no 100000002, so the total is rounded back to 100000000.', more: true},
    {from: 7, to: 8, hold: [BIG], reads: [2, 3, 4].map(i => [0, 'a', i]), say: 'The same happens three more times. Each 2 gets lost.'},
    {from: 9, to: 9, hold: [BIG], stores: [[0, 'out', 0]], arrays: {out: [BIG]}, say: 'The thread stores the total. It is 8 too small.'},
    {from: 16, to: 16, arrays: {out: [BIG]}, say: 'Output shows 100000000. No error message says that four numbers are missing.'},
  ],
  after: `<h3>How do you keep the small numbers?</h3>
<p>Use a type that keeps more digits. <code>np.float64</code> keeps about 16 digits, and takes twice as much memory for each number. Only the total needs this type. The numbers in <code>a</code> can stay as they are.</p>
<p>The order matters too. If the small numbers come first, their total has become large enough when the large number comes.</p>
<p>How many digits a type keeps is called its <strong>precision</strong>.</p>
<p class="takeaway"><strong>Remember:</strong> give a long sum a total with more digits than its numbers have.</p>`,
  tryIt: 'Put the large number last: <code>[2, 2, 2, 2, 100000000]</code>. What is the total now?',
  fix: {
    goal: 'A company sold 100000000 parts up to last week, and 3, 1, 2 and 1 this week. Output should show 100000007, but this week is missing from the total. Change one line of the kernel.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def add(a, out):
    total = np.float32(0)
    for n in a:
        total += n
    out[0] = total

numbers = [100000000, 3, 1, 2, 1]
a = np.array(numbers, np.float32)
zeros = np.zeros(1, np.float64)
out = cuda.to_device(zeros)
add[1, 1](cuda.to_device(a), out)
print(int(out.copy_to_host()[0]))
`, wanted: '100000007',
    hints: ['The array <code>out</code> has room for enough digits. Which other place holds the total while the thread adds?', 'Give the total a type that keeps about 16 digits. Look in Manuals, under the calls that make and read arrays.'],
    solution: [['total = np.float32(0)', 'total = np.float64(0)']],
    again: {find: /100000000, 3, 1, 2, 1/, put: '100000000, 5, 2, 1, 1', wanted: '100000009', words: 'The total is right for these numbers, but wrong for other ones. Let the thread add up the numbers in <code>a</code>.'},
    pass: 'The total now keeps about 16 digits, so every small number counts.',
  },
  done: 'You know why a sum can lose small numbers, and which type keeps them.',
};
