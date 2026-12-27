// SPDX-License-Identifier: MIT
import {twoWays} from '../openings.mjs';
const TENTHS = ['.1', '.2', '.5', '1'], all = [0, 1, 2, 3];
const map = {arrays: [{name: 'a', values: [1, 2, 5, 10]}, {name: 'out', values: [0, 0, 0, 0]}], threads: 4, group: 'one block'};
export default {
  id: 'rounding', title: 'Rounding or a fault?',
  objective: 'Compare results that are rounded, and still find a real fault.',
  topics: ['rounding', 'float32'],
  intro: `<p>A good test works out the same results in a second way, and compares. Here the kernel divides four numbers by 10, and NumPy does the same on the CPU.</p>
<ul>
<li>Line 10: <code>np.float32</code> is a type for numbers with a decimal point. It keeps about 7 digits. Many GPU programs use this type.</li>
<li>Line 14: NumPy works out <code>want</code> with a larger type. It keeps about 16 digits.</li>
<li>Line 15 compares each pair of numbers, and prints True where both are equal.</li>
</ul>
${twoWays}`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def tenth(a, out):
    i = cuda.grid(1)
    out[i] = a[i] / 10

a = np.array([1, 2, 5, 10])
zeros = np.zeros(4, np.float32)
out = cuda.to_device(zeros)
tenth[1, 4](cuda.to_device(a), out)
got = out.copy_to_host()
want = a / 10
print(got == want)
`, look: [[7, 7], [9, 10], [13, 15]],
  question: 'The results are 0.1, 0.2, 0.5 and 1. The kernel has no fault. What will Output show?',
  choices: {A: '[False False  True  True]', B: '[ True  True  True  True]', C: '[False False False False]'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> The computer cannot store 0.1 and 0.2 exactly. The two types round these numbers in different places, so the pairs are not equal.',
    B: '<strong>Not quite: it is A.</strong> The computer cannot store 0.1 and 0.2 exactly. The two types round these numbers in different places, so the pairs are not equal.',
    C: '<strong>Not quite: it is A.</strong> Both types store 0.5 and 1 exactly. Only 0.1 and 0.2 are rounded, and the two types round them in different places.',
    '': '<strong>The answer is A.</strong> The computer cannot store 0.1 and 0.2 exactly. The two types round these numbers in different places, so the pairs are not equal.',
  },
  mapIntro: 'Watch what happens to 0.1. The picture has little room, so it shows 0.1 as .1.',
  map,
  places: [
    {from: 6, to: 6, hold: all, say: 'Each thread gets a number of its own.'},
    {from: 7, to: 7, hold: TENTHS, reads: all.map(i => [i, 'a', i]), stores: all.map(i => [i, 'out', i]), arrays: {out: TENTHS}, say: 'Each thread divides one number and stores the result. For 0.1, the nearest number that <code>np.float32</code> has is about 0.1000000015.'},
    {from: 14, to: 14, arrays: {out: TENTHS}, say: 'The CPU divides too. The nearest number to 0.1 in the larger type differs only after 16 zeros, so it is not the same number.'},
    {from: 15, to: 15, arrays: {out: TENTHS}, say: 'The first two pairs are not equal. In the last two pairs both types hold exactly 0.5 and exactly 1.'},
  ],
  after: `<h3>How do you compare such numbers?</h3>
<p>Ask whether two numbers are close, and not whether they are equal. The call <code>np.isclose(got, want)</code> does this. It allows a small difference, about 1 in 100000.</p>
<p>A real fault is almost always larger than that. So this test accepts the rounding and still finds the fault.</p>
<p class="takeaway"><strong>Remember:</strong> compare numbers with a decimal point with <code>np.isclose</code>, not with <code>==</code>.</p>`,
  tryIt: 'Change <code>got == want</code> to <code>np.isclose(got, want)</code>. Are the four results close enough now?',
  fix: {
    goal: 'This kernel changes temperatures from Celsius to Fahrenheit. The test allows for rounding, but two results are still wrong. Output should show [ True  True  True  True]. Change one line of the kernel.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def heat(c, out):
    i = cuda.grid(1)
    out[i] = c[i] * 9 // 5 + 32

c = np.array([0, 10, 21, 37])
zeros = np.zeros(4, np.float32)
out = cuda.to_device(zeros)
heat[1, 4](cuda.to_device(c), out)
got = out.copy_to_host()
want = c * 9 / 5 + 32
print(np.isclose(got, want))
`, wanted: '[ True  True  True  True]', lines: 1,
    hints: ['Print <code>got</code> and <code>want</code> before the last line. How large is the difference for 21 degrees? Can rounding do that?', 'The kernel loses everything after the decimal point. Compare the way it divides with the line that works out <code>want</code>.'],
    solution: [['* 9 // 5 + 32', '* 9 / 5 + 32']],
    again: {find: /0, 10, 21, 37/, put: '3, 8, 12, 41', wanted: '[ True  True  True  True]', words: 'The program is right for these four temperatures, but wrong for others. Let the kernel work out each result from <code>c</code>.'},
    refuse: source => /^want = c \* 9 \/ 5 \+ 32\s*$/m.test(source.replace(/#.*/g, '')) && /^print\(np\.isclose\(got, want\)\)/m.test(source) && /^got = out\.copy_to_host\(\)/m.test(source) ? '' :
      'The test itself is right. Leave the lines with <code>got</code>, <code>want</code> and <code>np.isclose</code> as they were, and change the kernel.',
    pass: 'The operator <code>//</code> cuts off what comes after the decimal point, and <code>/</code> keeps it. A difference of 0.8 degrees is no rounding.',
  },
  done: 'You can compare rounded results, and tell a rounding difference from a fault.',
};
