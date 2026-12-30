// SPDX-License-Identifier: MIT
const HEART = ['10, 10, 10, 10, 10, 10, 10, 10', '10, 50, 50, 10, 10, 50, 50, 10', '50, 90, 50, 50, 50, 50, 50, 50', '50, 90, 50, 50, 50, 50, 50, 50',
  '50, 50, 50, 50, 50, 50, 50, 50', '10, 50, 50, 50, 50, 50, 50, 10', '10, 10, 50, 50, 50, 50, 10, 10', '10, 10, 10, 50, 50, 10, 10, 10'];
const numbers = rows => rows.join().split(',').map(Number), bright = rows => numbers(rows).map(n => Math.min(4 * n, 255));
const ROW = HEART[4], OTHER = '20, 60, 70, 30, 30, 80, 60, 20', other = HEART.with(4, OTHER);
const program = `from numba import cuda
import numpy as np

@cuda.jit
def brighten(a, out):
    i = cuda.grid(1)
    if i < out.size:
        out[i] = a[i]

picture = np.array([
${HEART.map(row => '  ' + row + ',').join('\n')}
])
black = np.zeros(64, np.int32)
a = cuda.to_device(picture)
out = cuda.to_device(black)
brighten[2, 8](a, out)
rows = out.copy_to_host()
print(rows.reshape(8, 8))
`;
export default {
  id: 'brighten-a-picture', kind: 'task', title: 'Brighten a picture',
  objective: 'Make a dark picture four times as bright.',
  intro: `<p>A picture is an array of numbers. Each number says how bright one small square is, from 0 for black to 255 for white. Such a square is called a pixel. This picture has 8 rows with 8 pixels each, so the array has 64 places.</p>`,
  program,
  fix: {
    goal: `<p>The picture is too dark. Change the program, so that:</p>
<ul>
<li>the kernel works on all 64 pixels</li>
<li>each pixel becomes four times as bright</li>
<li>no number is larger than 255. For example, 4 * 90 is 360, so that pixel becomes 255.</li>
</ul>
<p>The function <code>min</code> gives the smaller of two numbers: <code>min(360, 255)</code> is 255. A kernel can use <code>min</code>.</p>`,
    program, given: numbers(HEART), wanted: bright(HEART),
    again: {find: new RegExp(ROW), put: OTHER, wanted: bright(other), words: 'The picture is right, but the program is wrong for another picture. Let the kernel calculate each number from <code>a[i]</code>.'},
    // Says what is still wrong, from the numbers that the program printed.
    explain(got) {
      const want = bright(HEART), dark = numbers(HEART);
      if (got.length !== 64) return 'The page looks for 64 numbers in Output. Leave the last two lines as they are.';
      const done = got.findLastIndex(n => n !== 0) + 1;
      if (done < 64) return `The kernel worked on ${done} pixels, and the picture has 64. How many blocks start, and how many threads does each block have?`;
      if (got.some(n => n > 255)) return 'All 64 pixels are there, but some numbers are larger than 255. Which function gives the smaller of two numbers?';
      if (got.every((n, i) => n === dark[i])) return 'The kernel copies all 64 pixels now. Next, make each pixel four times as bright on line 8.';
      const wrong = got.findIndex((n, i) => n !== want[i]);
      return wrong < 0 ? '' : `Place ${wrong} of the array is ${got[wrong]}, and it should be ${want[wrong]}. The old number is ${dark[wrong]}.`;
    },
    solution: [['        out[i] = a[i]', '        out[i] = min(4 * a[i], 255)'], ['brighten[2, 8](a, out)', 'brighten[8, 8](a, out)']],
    pass: 'Your kernel ran in one thread for each pixel, and all pixels were ready after one launch. Programs brighten real photos in the same way, with millions of pixels.',
  },
  done: 'This was the last page of the chapter “Your first GPU programs”. You can start threads in blocks, give each thread its own place, and work on a whole array.',
};
