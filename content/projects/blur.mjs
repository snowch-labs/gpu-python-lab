// SPDX-License-Identifier: MIT
// The project of part 1. One program goes through all its steps: each step begins with the
// program that passed the step before. README.md in this folder's parent says what a project holds.
import {barrierFault, orderOf, paramName, sharedName} from '../barriers.mjs';

// The picture: a letter F, 8 rows of 8 pixels. AGAIN is another row 3, for the second run of a check.
const F = ['0, 0, 0, 0, 0, 0, 0, 0', '0, 180, 180, 180, 180, 180, 0, 0', '0, 180, 0, 0, 0, 0, 0, 0', '0, 180, 180, 180, 180, 0, 0, 0',
  '0, 180, 0, 0, 0, 0, 0, 0', '0, 180, 0, 0, 0, 0, 0, 0', '0, 180, 0, 0, 0, 0, 0, 0', '0, 0, 0, 0, 0, 0, 0, 0'];
const ROW = /0, 180, 180, 180, 180, 0, 0, 0/, AGAIN = '0, 180, 180, 0, 0, 0, 0, 0';
const numbers = rows => rows.join().split(',').map(Number);
export const PICTURE = numbers(F), OTHER = numbers(F.with(3, AGAIN));

// What each step should print, worked out here. `sum` adds, `n` counts, and `by(s, n)` makes the pixel.
const at = (p, r, c) => p[8 * r + c];
function square(p, rows, by = Math.floor) {
  return p.map((_, i) => {
    const r = i >> 3, c = i % 8;
    let s = 0, n = 0;
    for (let y = rows ? Math.max(r - 1, 0) : r; y < (rows ? Math.min(r + 2, 8) : r + 1); y++)
      for (let x = Math.max(c - 1, 0); x < Math.min(c + 2, 8); x++) { s += at(p, y, x); n++; }
    return by(s, n);
  });
}
const mean = (s, n) => Math.floor(s / n);
export const rowBlur = p => square(p, false, mean), blur = p => square(p, true, mean);
const total = p => blur(p).reduce((a, b) => a + b, 0);
const turned = p => p.map((_, i) => at(p, i % 8, i >> 3));
const same = (a, b) => a.length === b.length && a.every((n, i) => n === b[i]);

const HEAD = `from numba import cuda
import numpy as np

@cuda.jit
`;
const HOST = (more = false) => `rows = np.array([
${F.map(row => `  ${row},`).join('\n')}
])
picture = rows.reshape(8, 8)
zeros = np.zeros((8, 8), np.int64)
a = cuda.to_device(picture)
out = cuda.to_device(zeros)
${more ? `one = np.zeros(1, np.int64)
total = cuda.to_device(one)
blur[2, 32](a, out, total)
print(out.copy_to_host())
print(total.copy_to_host())` : `blur[2, 32](a, out)
print(out.copy_to_host())`}
`;
const PLACE = `    i = cuda.grid(1)
    r = i // 8
    c = i % 8
`;
const COLUMNS = `    x0 = max(c - 1, 0)
    x1 = min(c + 2, 8)
`;
const ROWS = `    y0 = max(r - 1, 0)
    y1 = min(r + 2, 8)
`;
const IN_ROW = `    s = 0
    n = 0
    for x in range(x0, x1):
        s += a[r, x]
        n += 1
`;
const IN_SQUARE = `    s = 0
    n = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            s += a[y, x]
            n += 1
`;
const GIVEN = `${HEAD}def blur(a, out):
    i = cuda.grid(1)
    # Your code here

${HOST()}`;
const ONE = `${HEAD}def blur(a, out):
${PLACE}    out[r, c] = a[r, c]

${HOST()}`;
const TWO = `${HEAD}def blur(a, out):
${PLACE}${COLUMNS}${IN_ROW}    out[r, c] = s // n

${HOST()}`;
const THREE = `${HEAD}def blur(a, out):
${PLACE}${COLUMNS}${ROWS}${IN_SQUARE}    out[r, c] = s // n

${HOST()}`;
const FOUR = `${HEAD}def blur(a, out, total):
${PLACE}${COLUMNS}${ROWS}${IN_SQUARE}    v = s // n
    out[r, c] = v
    cuda.atomic.add(total, 0, v)

${HOST(true)}`;
const FIVE = `${HEAD}def blur(a, out, total):
    b = cuda.shared.array(
        1, np.int64)
    t = cuda.threadIdx.x
    if t == 0:
        b[0] = 0
    cuda.syncthreads()
${PLACE}${COLUMNS}${ROWS}${IN_SQUARE}    v = s // n
    out[r, c] = v
    cuda.atomic.add(b, 0, v)
    cuda.syncthreads()
    if t == 0:
        cuda.atomic.add(
            total, 0, b[0])

${HOST(true)}`;

// The checks of every step look at the 64 numbers of the picture first.
const COUNT = 'The page looks for the 64 numbers of the picture in Output. Leave the last lines of the program as they are.';
const compare = (got, want) => {
  const wrong = got.findIndex((n, i) => n !== want[i]);
  return `Row ${wrong >> 3}, column ${wrong % 8} of your picture is ${got[wrong]}, and it should be ${want[wrong]}.`;
};
const again = (wanted, words) => ({find: ROW, put: AGAIN, wanted, words});
const RACE = 'Output is right, but the program does not give the same Output with all 64 threads in one block. A thread may add only when the value that it adds is ready, and the total is read only after all additions.';

// The total of the threads of one block: block 0 has rows 0 to 3, and block 1 rows 4 to 7.
const half = (p, k) => blur(p).slice(32 * k, 32 * k + 32).reduce((a, b) => a + b, 0);
function totalHints(got, {blocks}) {
  const want = blur(PICTURE), picture = got.slice(0, 64), [sum] = got.slice(64);
  if (got.length === 64 && same(got, want)) return 'The picture is right. Now print the total after it, with <code>print(total.copy_to_host())</code>.';
  if (got.length !== 65) return 'The page looks for 65 numbers in Output: the 64 numbers of the picture, and then the total.';
  if (!same(picture, want)) return `The picture should stay as it was after step 3. ${compare(picture, want)}`;
  if (sum === 0) return blocks ? 'The picture is right, but the total is 0. After the block has waited, thread 0 of each block should add the block total to place 0 of <code>total</code>.'
    : 'The picture is right, but the total is 0. Each thread should add its pixel to place 0 of <code>total</code>, with <code>cuda.atomic.add</code>.';
  if (blocks && (sum === half(PICTURE, 0) || sum === half(PICTURE, 1))) return `The picture is right, but the total is ${sum}. That is the total of one block only. Both blocks should add their totals to <code>total</code>.`;
  return `The picture is right, but the total is ${sum}, and it should be ${total(PICTURE)}. ${blocks
    ? 'Check that thread 0 of each block sets the shared total to 0, that each thread adds its own pixel to the shared total, and that only thread 0 adds the block total to <code>total</code>.'
    : 'Each of the 64 threads should add its own pixel to place 0 of <code>total</code> once, with <code>cuda.atomic.add</code>.'}`;
}

// What step 5 does not allow, read from the program: the simulated GPU runs a block of 32 threads
// in step, so a missing barrier often gives the right numbers.
const BARRIER = {
  inside: 'A barrier stands inside an <code>if</code> or a loop, so some threads can skip it. Put <code>cuda.syncthreads()</code> at the first level of the kernel.',
  'before-add': 'No barrier stands between the line that sets the shared total to 0 and the line that adds. The simulated GPU can still give the right numbers, but on a real GPU a thread may add before the 0 is there.',
  'before-read': 'No barrier stands between the line that adds to the shared total and the line that reads it. The simulated GPU can still give the right numbers, but on a real GPU thread 0 may read before all threads have added.',
};
// Many threads change one place with +=, so a real GPU could lose some of the changes.
const plus = (source, name) => name && new RegExp(`\\b${name}(\\[[^\\]\\n]*\\])\\s*(\\+=|=\\s*${name}\\1\\s*\\+)`).test(source.replace(/#.*/g, ''));
const PLUS = name => `Several threads add to <code>${name}[0]</code> without <code>cuda.atomic.add</code>, so a real GPU could lose some of the changes. The simulated GPU does not always show this.`;
const addTotal = source => plus(source, paramName(source, 2)) ? PLUS(paramName(source, 2)) : '';
function shareFirst(source) {
  const shared = sharedName(source), whole = paramName(source, 2);
  if (plus(source, shared)) return PLUS(shared);
  if (plus(source, whole)) return PLUS(whole);
  if (!shared) return 'In this step the threads of a block add up in shared memory first. The program needs a shared array, made with <code>cuda.shared.array</code>.';
  if (!orderOf(source, shared).includes('A')) return `No thread adds to the shared array <code>${shared}</code>. Each thread should add its pixel to place 0 of <code>${shared}</code>.`;
  if (whole && new RegExp(`^ {4}cuda\\.atomic\\.add\\(\\s*${whole}\\b`, 'm').test(source)) return `Every thread adds to <code>${whole}</code> in the GPU’s memory. In this step only thread 0 of each block adds to <code>${whole}</code>, and it adds the block total.`;
  return BARRIER[barrierFault(source, shared)] ?? '';
}

export default {
  id: 'blur-a-picture',
  part: 0,
  title: 'Blur a picture',
  objective: 'Write one program in five steps that blurs a picture and adds up how bright it is.',
  intro: `<p>A blur makes a picture soft. Each pixel becomes the mean of itself and the pixels around it, so a sharp edge turns into a soft one. Programs blur photos in this way, with one thread for each pixel.</p>
<p>In this project you write one program in five steps. Each step begins with your program from the step before. The page checks each step. Hints and an outline open when you ask for them, and the answer comes after three wrong tries.</p>
<p>The project is optional. It uses what the chapters from “Your first GPU programs” to “Patterns that programs share” showed.</p>`,
  finished: {
    text: 'Your finished program blurs the letter F, and adds up how bright the blurred picture is, with only one addition to the GPU’s memory from each block.',
    pictures: [['The picture', PICTURE], ['After the blur', blur(PICTURE)]],
  },
  steps: [{
    id: 'own-pixel',
    title: 'One thread for each pixel',
    goal: `<p>The program starts 64 threads, one for each pixel. The picture is in <code>a</code> as 8 rows of 8 pixels, so <code>a[r, c]</code> is the pixel in row <code>r</code> and column <code>c</code>.</p>
<p>Let thread <code>i</code> work out its row and its column. Then let the thread copy its pixel from <code>a</code> into the same place of <code>out</code>. Output should show the picture as it is.</p>`,
    help: ['Row 0 holds the pixels of threads 0 to 7, and row 1 those of threads 8 to 15. So the row of thread <code>i</code> is <code>i // 8</code>, and its column is the remainder, <code>i % 8</code>.',
      'Three lines are enough: one for the row, one for the column, and one that copies <code>a[r, c]</code> into <code>out[r, c]</code>.'],
    outline: ['the row r of thread i', 'the column c of thread i', 'copy the pixel in row r and column c from a into out'],
    program: GIVEN,
    wanted: PICTURE,
    explain(got) {
      if (got.length !== 64) return COUNT;
      if (got.every(n => n === 0)) return 'Every pixel of <code>out</code> is 0, so the picture is black. Each thread should copy its pixel from <code>a</code> into <code>out</code>.';
      if (same(got, turned(PICTURE))) return 'The picture is turned over: its rows are now its columns. The row of thread <code>i</code> is <code>i // 8</code>, and its column is <code>i % 8</code>.';
      return `${compare(got, PICTURE)} Each thread should copy the pixel in its own row and column.`;
    },
    again: again(OTHER, 'Your picture is right, but the program is wrong for another picture. Let each thread copy its own pixel from <code>a</code>.'),
    answer: ONE,
    why: 'Thread <code>i</code> has row <code>i // 8</code> and column <code>i % 8</code>, so each of the 64 threads has a pixel of its own.',
    pass: 'Each thread knows its row and its column now. The next steps use both to find the pixels around its own.',
  }, {
    id: 'row-blur',
    title: 'Blur along the row',
    goal: `<p>Now blur along the rows. Each pixel of <code>out</code> becomes the mean of three pixels of <code>a</code> in its row: the pixel before it, the pixel itself and the pixel after it.</p>
<p>A pixel in the first or the last column has only two of these pixels. It becomes the mean of those two.</p>
<p>Use whole numbers: add the pixels, and divide the sum with <code>//</code>. For example, <code>360 // 3</code> is 120. <code>range(x0, x1)</code> gives the numbers from <code>x0</code> up to <code>x1</code>, without <code>x1</code>: <code>range(2, 5)</code> gives 2, 3 and 4.</p>`,
    help: ['The first column to add is <code>max(c - 1, 0)</code>, which is never less than 0. The column after the last one to add is <code>min(c + 2, 8)</code>, which is never more than 8.',
      'Keep the sum in one variable and the number of pixels that you added in another one. A loop over the columns adds to both.'],
    outline: ['the first column x0 to add, and the column x1 after the last one', 'a sum s and a count n, both 0', 'a loop over x in range(x0, x1) that adds a[r, x] to s, and 1 to n', 'store s // n in out[r, c]'],
    wanted: rowBlur(PICTURE),
    explain(got) {
      const want = rowBlur(PICTURE);
      if (got.length !== 64) return COUNT;
      if (same(got, PICTURE)) return 'Output shows the picture as it was, without a blur. Each pixel of <code>out</code> should be the mean of the pixels before and after it in the row, and of the pixel itself.';
      if (same(got, square(PICTURE, false, s => s))) return 'Output shows sums: row 1, column 2 is 540, and it should be 180. Divide each sum by the number of pixels that you added.';
      if (same(got, square(PICTURE, false, s => Math.floor(s / 3)))) return 'Columns 1 to 6 are right. In the first and the last column, a pixel has only two pixels in its row to add, so divide by 2 there.';
      if (same(got, turned(rowBlur(turned(PICTURE))))) return 'This picture is blurred up and down, along the columns. In this step, blur along the rows: add the pixels before and after a pixel in the same row.';
      return `${compare(got, want)} Row 1 should begin with 90, 120 and 180: 90 is (0 + 180) // 2, and 120 is (0 + 180 + 180) // 3.`;
    },
    again: again(rowBlur(OTHER), 'Your picture is right, but the program is wrong for another picture. Let each thread work out its pixel from the pixels of <code>a</code>.'),
    answer: TWO,
    why: 'The loop adds the pixels of the row from column <code>x0</code> to column <code>x1 - 1</code>, and <code>n</code> counts them, so the edges divide by 2.',
    pass: 'The letter is blurred along its rows. Each thread worked out its own pixel, and no thread waited for another one.',
  }, {
    id: 'square-blur',
    title: 'Blur in both directions',
    goal: `<p>A blur also mixes each pixel with the rows above and below it. Let each pixel of <code>out</code> become the mean of the square of 3 rows and 3 columns around it in <code>a</code>.</p>
<p>At the edge of the picture, use only the pixels that are in the picture. A corner pixel has 4 of them, and another pixel at the edge has 6.</p>`,
    help: ['Work out the first row <code>y0</code> and the row <code>y1</code> after the last one, as you did for the columns.',
      'Put the loop over the columns inside a loop over the rows. Then the lines inside run once for each pixel of the square, and add <code>a[y, x]</code>.'],
    outline: ['the first row y0 to add, and the row y1 after the last one', 'a loop over y in range(y0, y1)', 'inside it, the loop over the columns, which adds a[y, x] to s, and 1 to n'],
    wanted: blur(PICTURE),
    explain(got) {
      const want = blur(PICTURE);
      if (got.length !== 64) return COUNT;
      if (same(got, rowBlur(PICTURE))) return 'Output shows the blur along the rows from step 2. Now add the pixels in the rows above and below too.';
      if (same(got, square(PICTURE, true, s => s))) return 'Output shows sums: the first pixel is 180, and it should be 45. Divide each sum by the number of pixels that you added.';
      if (same(got, square(PICTURE, true, s => Math.floor(s / 9)))) return 'The pixels away from the edge of the picture are right. At the edge, a square has fewer pixels: 4 at a corner, and 6 at another pixel of the edge. Divide each sum by the number of pixels that you added.';
      return `${compare(got, want)} The first pixel should be 45: the corner has four pixels, 0 + 0 + 0 + 180, and 180 // 4 is 45.`;
    },
    again: again(blur(OTHER), 'Your picture is right, but the program is wrong for another picture. Let each thread work out its pixel from the pixels of <code>a</code>.'),
    answer: THREE,
    why: 'The two loops go through the square around the pixel. <code>max</code> and <code>min</code> keep the square inside the picture, and <code>n</code> counts its pixels.',
    pass: 'Your program blurs the picture. The bright letter has soft edges now, and the dark pixels beside it are a little brighter.',
  }, {
    id: 'how-bright',
    title: 'Add up how bright it is',
    goal: `<p>How bright is the blurred picture? Add up all its pixels on the GPU, in a third array <code>total</code> with one place. Each thread adds the pixel that it stores in <code>out</code>. Print <code>total</code> after the picture.</p>
<p>Many threads add to the same place. With <code>cuda.atomic.add(total, 0, v)</code> the additions to place 0 come one after another, so none of them is lost.</p>`,
    help: ['On the CPU, make <code>total</code> in the same way as <code>out</code>, from <code>np.zeros(1, np.int64)</code>. Give it to the kernel as a third argument, and print <code>total.copy_to_host()</code> at the end.',
      'In the kernel, keep <code>s // n</code> in a variable <code>v</code>. Store <code>v</code> in <code>out</code>, and add <code>v</code> to place 0 of <code>total</code>.'],
    outline: ['in the kernel: a third parameter, total', 'keep s // n in v, store v in out[r, c], and add v to place 0 of total', 'on the CPU: total with one place, 0, on the GPU', 'start the kernel with total, and print total after the picture'],
    wanted: [...blur(PICTURE), total(PICTURE)],
    explain: got => totalHints(got, {blocks: false}),
    refuse: addTotal,
    race: RACE,
    again: again([...blur(OTHER), total(OTHER)], 'Your Output is right, but the program is wrong for another picture. Let each thread add the pixel that it stores.'),
    answer: FOUR,
    why: '<code>cuda.atomic.add</code> lets 64 threads add to the same place without losing an addition.',
    pass: 'All 64 threads added to the same place in the GPU’s memory, one after another. The last step needs only 2 of these additions.',
  }, {
    id: 'block-total',
    title: 'One addition from each block',
    goal: `<p>In step 4, all 64 additions went to one place in the GPU’s memory, one after another. Each block has a shared memory of its own, inside the SM that runs the block.</p>
<p>Let the threads of each block add up their pixels in a shared array first. Then one thread of each block adds that block total to <code>total</code>. Only 2 additions reach the GPU’s memory then, one from each block. Output stays the same.</p>`,
    help: ['Make a shared array with one place: <code>cuda.shared.array(1, np.int64)</code>. Thread 0 of the block sets that place to 0. Then the block waits with <code>cuda.syncthreads()</code>, so that no thread adds before the 0 is there.',
      'After the additions, the block waits once more. Then thread 0 of the block adds the block total to place 0 of <code>total</code>. <code>cuda.threadIdx.x</code> is the number of a thread in its block.'],
    outline: ['a shared array b with one place, and t, the number of the thread in its block', 'thread 0 sets b[0] to 0, and then the block waits', 'each thread adds v to b[0], not to total', 'the block waits, and then thread 0 adds b[0] to place 0 of total'],
    wanted: [...blur(PICTURE), total(PICTURE)],
    explain: got => totalHints(got, {blocks: true}),
    refuse: shareFirst,
    race: RACE,
    again: again([...blur(OTHER), total(OTHER)], 'Your Output is right, but the program is wrong for another picture. Let each block add up the pixels that its threads store.'),
    answer: FIVE,
    why: 'The 64 additions go to the shared memory of each block. Then 2 additions, one from each block, go to the GPU’s memory.',
    pass: 'Your kernel blurs the picture with one thread for each pixel, and makes only one addition to the GPU’s memory from each block. Programs that work on photos with millions of pixels are built in the same way.',
  }],
};
