// SPDX-License-Identifier: MIT
// The project of part 3. One program goes through all its steps: each step begins with the
// program that passed the step before. README.md in this folder's parent says what a project holds.

// The picture: a letter P, 8 rows of 8 pixels. Rows 1 to 6 of its blur all differ, so a wrong
// edge row shows, and the blur of rows 3 and 4, beside the middle, needs both halves. AGAIN is
// another row 4, for the second run of a check.
const LETTER = ['0, 0, 0, 0, 0, 0, 0, 0', '0, 240, 240, 240, 240, 0, 0, 0', '0, 240, 0, 0, 0, 240, 0, 0', '0, 240, 0, 0, 0, 240, 0, 0',
  '0, 240, 240, 240, 0, 0, 0, 0', '0, 240, 0, 0, 0, 0, 0, 0', '0, 240, 0, 0, 0, 0, 0, 0', '0, 0, 0, 0, 0, 0, 0, 0'];
const ROW = /0, 240, 240, 240, 0, 0, 0, 0/, AGAIN = '0, 240, 0, 240, 240, 0, 0, 0';
const numbers = rows => rows.join().split(',').map(Number);
export const PICTURE = numbers(LETTER), OTHER = numbers(LETTER.with(4, AGAIN));

// What each step should print, worked out here. A picture is a list of rows here, and the kernel
// is `pass`: it blurs `count` rows of `rows` from row `first` on, and reads only the first `height`
// rows, as the learner's kernel does with its parameter `rows`.
const rowsOf = p => Array.from({length: p.length / 8}, (_, r) => p.slice(8 * r, 8 * r + 8));
function pass(rows, {first = 0, count = rows.length, height = rows.length} = {}) {
  const out = [];
  for (let r = first; r < first + count; r++) out.push(rows[r].map((_, c) => {
    let s = 0, n = 0;
    for (let y = Math.max(r - 1, 0); y < Math.min(r + 2, height); y++)
      for (let x = Math.max(c - 1, 0); x < Math.min(c + 2, 8); x++) { s += rows[y][x]; n++; }
    return Math.floor(s / n);
  }));
  return out;
}
const flat = rows => rows.flat();
export const blur = p => flat(pass(rowsOf(p)));
// Each half blurred by itself: the rows beside the middle miss the other half.
export const seam = p => { const rows = rowsOf(p); return flat([...pass(rows.slice(0, 4)), ...pass(rows.slice(4))]); };
// Two rounds on two GPUs. `halos(round, top, bottom)` gives the rows that GPU 0 and GPU 1 have
// beside their own halves in that round, from the rows of the round before.
function twoRounds(p, halos) {
  let [top, bottom] = [rowsOf(p).slice(0, 4), rowsOf(p).slice(4)];
  for (const round of [0, 1]) {
    const [under, over] = halos(round, top, bottom);
    [top, bottom] = [pass([...top, under], {count: 4}), pass([over, ...bottom], {first: 1, count: 4})];
  }
  return flat([...top, ...bottom]);
}
export const twice = p => blur(blur(p));
const same = (a, b) => a.length === b.length && a.every((n, i) => n === b[i]);

const HEAD = `from numba import cuda
import numpy as np

@cuda.jit
`;
const KERNEL = (halo = false) => `def blur(a, out, rows${halo ? ', first' : ''}):
    i = cuda.grid(1)
    r = i // 8${halo ? ' + first' : ''}
    c = i % 8
    x0 = max(c - 1, 0)
    x1 = min(c + 2, 8)
    y0 = max(r - 1, 0)
    y1 = min(r + 2, rows)
    s = 0
    n = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            s += a[y, x]
            n += 1
    out[r, c] = s // n

values = np.array([
${LETTER.map(row => `  ${row},`).join('\n')}
])
p = values.reshape(8, 8)
`;
const ONE = `${HEAD}${KERNEL()}a = cuda.to_device(p)
o = cuda.device_array_like(a)
blur[2, 32](a, o, 8)
print(o.copy_to_host())
`;
const HALVES = `${HEAD}${KERNEL()}cuda.select_device(0)
a = cuda.to_device(p[:4])
oa = cuda.device_array_like(a)
blur[1, 32](a, oa, 4)
cuda.select_device(1)
b = cuda.to_device(p[4:])
ob = cuda.device_array_like(b)
blur[1, 32](b, ob, 4)
y = oa.copy_to_host()
z = ob.copy_to_host()
print(np.concatenate((y, z)))
`;
const START = `${HEAD}${KERNEL(true)}cuda.select_device(0)
a = cuda.to_device(p[:5])
oa = cuda.device_array_like(a)
blur[1, 32](a, oa, 5, 0)
`;
const EDGES = `${START}cuda.select_device(1)
b = cuda.to_device(p[3:])
ob = cuda.device_array_like(b)
blur[1, 32](b, ob, 5, 1)
y = oa.copy_to_host()[:4]
z = ob.copy_to_host()[1:]
print(np.concatenate((y, z)))
`;
const JOIN = `${START}g0 = cuda.current_context()
cuda.select_device(1)
b = cuda.to_device(p[3:])
ob = cuda.device_array_like(b)
blur[1, 32](b, ob, 5, 1)
g1 = cuda.current_context()
cuda.select_device(0)
g0.enable_peer_access(g1.handle)
w = cuda.device_array_like(p)
w[:4].copy_to_device(oa[:4])
w[4:].copy_to_device(ob[1:])
print(w.copy_to_host())
`;
const TWICE = `${START}g0 = cuda.current_context()
cuda.select_device(1)
b = cuda.to_device(p[3:])
ob = cuda.device_array_like(b)
blur[1, 32](b, ob, 5, 1)
g1 = cuda.current_context()
g1.enable_peer_access(g0.handle)
ob[:1].copy_to_device(oa[3:4])
blur[1, 32](ob, b, 5, 1)
cuda.select_device(0)
g0.enable_peer_access(g1.handle)
oa[4:].copy_to_device(ob[1:2])
blur[1, 32](oa, a, 5, 0)
w = cuda.device_array_like(p)
w[:4].copy_to_device(a[:4])
w[4:].copy_to_device(b[1:])
print(w.copy_to_host())
`;

// The checks of every step look at the 64 numbers of the picture first.
const COUNT = got => `Output should show 64 numbers, the 8 rows of 8 pixels of the picture. Your Output shows ${got.length} numbers.`;
const compare = (got, want) => {
  const wrong = got.findIndex((n, i) => n !== want[i]);
  return `Row ${wrong >> 3}, column ${wrong % 8} of your picture is ${got[wrong]}, and it should be ${want[wrong]}.`;
};
const again = (wanted, words) => ({find: ROW, put: AGAIN, wanted, words});
// Lines that run, without comments.
const code = source => source.replace(/#.*/g, '');
const BOTH = 'In this step both GPUs work. Select GPU 1 with <code>cuda.select_device(1)</code> before you copy the bottom half to it.';
// The GPUs on which the program starts `blur`: GPU 0 until a line selects another one.
// `starts` counts the lines that start it on each GPU, and `wide` is a start with a number of
// threads other than 32. A start with names in place of numbers is not counted as wide.
function launches(source) {
  const starts = [0, 0];
  let now = 0, wide = false, loop = false;
  for (const line of code(source).split('\n')) {
    // A start inside a loop outside the kernel counts as two starts.
    if (/^\S/.test(line)) loop = /^(for|while)\b/.test(line);
    const picked = /^\s*cuda\.select_device\(\s*(\d+)\s*\)/.exec(line);
    if (picked) now = Number(picked[1]);
    else if (/\bblur\s*\[/.test(line)) {
      starts[now] = (starts[now] ?? 0) + (loop && /^\s/.test(line) ? 2 : 1);
      const size = /\bblur\s*\[\s*(\d+)\s*,\s*(\d+)\s*\]/.exec(line);
      if (size && size[1] * size[2] !== 32) wide = true;
    }
  }
  return {on: new Set(starts.flatMap((n, gpu) => n ? [gpu] : [])), starts, wide};
}
const times = n => n === 1 ? 'once' : `${n} times`;
// `most` is how often each GPU may start blur: once in steps 1 to 3, twice in step 4.
function twoGpus(source, most = 1) {
  if (!/\bcuda\.select_device\(\s*1\s*\)/.test(code(source))) return BOTH;
  if (/\bto_device\(\s*p\s*(\[\s*0?\s*:\s*8?\s*\])?\s*\)/.test(code(source))) return 'Your program copies the whole picture <code>p</code> to a GPU. Each GPU needs only its own rows of <code>p</code>, such as <code>p[:4]</code>. For an empty array of 8 rows, use <code>cuda.device_array_like(p)</code>.';
  const {on, wide, starts} = launches(source);
  if (wide) return 'Each GPU blurs only its own 4 rows, 32 pixels, so start <code>blur</code> with 32 threads, for example <code>[1, 32]</code>.';
  if (!on.has(0) || !on.has(1)) return `Your program starts <code>blur</code> only on GPU ${on.has(1) ? 1 : 0}. Each GPU should blur its own half, so start <code>blur</code> once with GPU 0 selected and once with GPU 1 selected.`;
  const over = starts.findIndex(n => n > most);
  if (over >= 0) return `Your program starts <code>blur</code> ${times(starts[over])} with GPU ${over} selected. In this step each GPU blurs its own half ${times(most)}.`;
  return '';
}
// From step 3 on, the halves are joined on GPU 0, so only the whole picture goes to the CPU.
function oneCopy(source, most = 1) {
  const both = twoGpus(source, most);
  if (both) return both;
  const copies = code(source).match(/\.copy_to_host\(/g)?.length ?? 0;
  return copies === 1 ? '' : copies > 1
    ? `Your program copies ${copies} arrays to the CPU. From this step on, join the halves on GPU 0, and copy only the whole picture to the CPU.`
    : 'Your program copies nothing to the CPU. Copy the whole picture from GPU 0 to the CPU, and print it.';
}

// In step 4 each GPU blurs its own rows twice: two starts of blur with each GPU selected.
function blurTwice(source) {
  const first = oneCopy(source, 2);
  if (first) return first;
  const {starts} = launches(source);
  return starts[0] >= 2 && starts[1] >= 2 ? '' : `Your program starts <code>blur</code> ${times(starts[0])} with GPU 0 selected, and ${times(starts[1])} with GPU 1 selected. In this step each GPU blurs its own rows twice, with the trade of the edge rows between the two blurs.`;
}

export default {
  id: 'blur-on-two-gpus',
  part: 2,
  title: 'A blur on two GPUs',
  objective: 'Write one program in four steps that blurs one picture on two GPUs, and gives the same picture as one GPU.',
  intro: `<p>A blur makes a picture soft. Each pixel becomes the mean of itself and the pixels around it. A large photo takes a lot of work, so a program can give each GPU one half of the photo.</p>
<p>The program in the editor blurs a picture on one GPU. In this project you change it in four steps, so that two GPUs blur the picture together. The page checks each step. Hints and an outline open when you ask for them, and the answer comes after three wrong tries.</p>
<p>The project is optional. It uses what chapters 1 to 5, 11 and 12 showed.</p>`,
  finished: {
    text: 'Your finished program blurs the letter P twice. Each GPU blurs one half, the GPUs trade their edge rows, and the result is the same picture as on one GPU.',
    pictures: [['The picture', PICTURE], ['Blurred twice', twice(PICTURE)]],
  },
  steps: [{
    id: 'half-on-each',
    title: 'Half a picture on each GPU',
    goal: `<p>The kernel <code>blur</code> gives each thread one pixel. Thread <code>i</code> has row <code>i // 8</code> and column <code>i % 8</code>. The pixel becomes the mean of the square of 3 rows and 3 columns around it. Only pixels inside the array count, and <code>rows</code> is the number of rows of the array. <code>range(y0, y1)</code> gives the rows from <code>y0</code> up to <code>y1</code>, without <code>y1</code>.</p>
<p>Let GPU 0 blur the top half, rows 0 to 3, and GPU 1 the bottom half. <code>p[:4]</code> is rows 0 to 3 of <code>p</code>, and <code>p[4:]</code> is rows 4 to 7. Each half needs 32 threads.</p>
<p>Copy both blurred halves to the CPU, and join them. <code>np.concatenate((y, z))</code> puts the rows of <code>z</code> under the rows of <code>y</code>. Rows 3 and 4 will not match the blur on one GPU yet.</p>`,
    help: ['Select GPU 0 with <code>cuda.select_device(0)</code>. Then copy <code>p[:4]</code> to it, make an array for the result beside it, and start the kernel there. Do the same on GPU 1 with <code>p[4:]</code>.',
      'Each half has 4 rows and 32 pixels, so start the kernel with <code>[1, 32]</code> and give it 4 as <code>rows</code>.'],
    outline: ['select GPU 0, copy p[:4] to it as a, and make oa like a', 'start blur on GPU 0 with one block of 32 threads and 4 rows', 'the same on GPU 1, with p[4:] as b and ob', 'copy oa and ob to the CPU, join them with np.concatenate, and print the result'],
    program: ONE,
    wanted: seam(PICTURE),
    explain(got) {
      const want = seam(PICTURE);
      if (got.length !== 64) return COUNT(got);
      if (same(got, PICTURE)) return 'Output shows the picture as it was, without a blur. Copy the results <code>oa</code> and <code>ob</code> to the CPU, not <code>a</code> and <code>b</code>.';
      if (same(got, blur(PICTURE))) return 'Output shows the blur on one GPU. In this step each GPU blurs only its own half, so rows 3 and 4 come out different.';
      if (same(got, [...want.slice(32), ...want.slice(0, 32)])) return 'Each half is right, but the bottom half stands on top. Put the result of GPU 0 first in <code>np.concatenate</code>.';
      return `${compare(got, want)} GPU 0 should blur <code>p[:4]</code>, and GPU 1 <code>p[4:]</code>, each as a picture of 4 rows. Then <code>np.concatenate</code> puts the result of GPU 0 above the result of GPU 1.`;
    },
    refuse: twoGpus,
    again: again(seam(OTHER), 'Your picture is right, but the program is wrong for another picture. Let each GPU blur the half of <code>p</code> that it got.'),
    answer: HALVES,
    why: 'Each GPU blurred a picture of 4 rows. Row 3 of the top half never saw row 4, so the two rows beside the middle differ from the blur on one GPU.',
    pass: 'Each GPU blurred its half. Look at rows 3 and 4. They differ from the blur on one GPU, because GPU 0 never saw row 4, and GPU 1 never saw row 3.',
  }, {
    id: 'edge-rows',
    title: 'One more row for each half',
    goal: `<p>A pixel in row 3 needs row 4, and a pixel in row 4 needs row 3. So give each GPU one more row, a halo, from the other half. GPU 0 gets rows 0 to 4, which is <code>p[:5]</code>. GPU 1 gets rows 3 to 7, which is <code>p[3:]</code>.</p>
<p>Each GPU still blurs only its own 4 rows, and reads all 5. Give the kernel a parameter <code>first</code>, the first row of its own half in the array: 0 on GPU 0, and 1 on GPU 1. Output should be the same picture as the blur on one GPU.</p>`,
    help: ['Thread <code>i</code> now blurs row <code>i // 8 + first</code> of the array. <code>rows</code> is 5 on both GPUs, because each array has 5 rows.',
      'The rows of a halo are not part of the result. Keep rows 0 to 3 of the result of GPU 0, <code>oa.copy_to_host()[:4]</code>, and rows 1 to 4 of the result of GPU 1, <code>ob.copy_to_host()[1:]</code>. Join those.'],
    outline: ['in the kernel: a parameter first, and the row r = i // 8 + first', 'GPU 0 gets p[:5], and the kernel runs with 5 rows and first 0', 'GPU 1 gets p[3:], and the kernel runs with 5 rows and first 1', 'keep rows 0 to 3 of the result of GPU 0 and rows 1 to 4 of GPU 1, join them, and print the result'],
    wanted: blur(PICTURE),
    explain(got) {
      const want = blur(PICTURE), rows = rowsOf(PICTURE);
      if (got.length !== 64) return COUNT(got);
      if (same(got, seam(PICTURE))) return 'Output is the picture of step 1: rows 3 and 4 still miss the other half. Give GPU 0 rows 0 to 4, and GPU 1 rows 3 to 7.';
      if (same(got, flat([...pass(rows.slice(0, 5), {count: 4, height: 4}), ...pass(rows.slice(3), {first: 1, count: 4, height: 4})])))
        return 'The kernel still reads only 4 rows of each array, so it never reads the last row. Each array has 5 rows now, so give the kernel 5 as <code>rows</code>.';
      return `${compare(got, want)} Each GPU should blur rows <code>first</code> to <code>first + 3</code> of its array of 5 rows. Then <code>np.concatenate</code> joins those rows.`;
    },
    refuse: twoGpus,
    again: again(blur(OTHER), 'Your picture is right, but the program is wrong for another picture. Let each GPU blur the rows of <code>p</code> that it got.'),
    answer: EDGES,
    why: 'With the halo, each pixel of rows 3 and 4 has all its neighbours, so each GPU blurs its rows as one GPU does.',
    pass: 'The picture is the same as the blur on one GPU. Each GPU blurred 32 pixels, and the halos cost one row each.',
  }, {
    id: 'join-on-one',
    title: 'Join the halves on GPU 0',
    goal: `<p>So far both halves went to the CPU, and the CPU joined them. Now join them on GPU 0, and copy only the whole picture to the CPU.</p>
<p>Make an array <code>w</code> of 8 rows on GPU 0, like <code>p</code>. Copy the blurred rows of GPU 0 into its top half, and the blurred rows of GPU 1 straight into its bottom half, with peer access. Output stays the same.</p>`,
    help: ['<code>cuda.current_context()</code> gives the context of the selected GPU, so keep it as <code>g0</code> on GPU 0 and as <code>g1</code> on GPU 1. Then select GPU 0, and call <code>g0.enable_peer_access(g1.handle)</code>.',
      '<code>w[4:].copy_to_device(ob[1:])</code> copies rows 1 to 4 of <code>ob</code>, on GPU 1, into rows 4 to 7 of <code>w</code>, on GPU 0. Copy <code>oa[:4]</code> into <code>w[:4]</code> in the same way.'],
    outline: ['keep cuda.current_context() as g0 on GPU 0, and as g1 on GPU 1', 'select GPU 0, and give it peer access to GPU 1', 'make w like p on GPU 0', 'copy oa[:4] into w[:4], and ob[1:] into w[4:]', 'copy w to the CPU, and print it'],
    wanted: blur(PICTURE),
    explain(got) {
      const want = blur(PICTURE), rows = rowsOf(PICTURE);
      if (got.length !== 64) return COUNT(got);
      if (same(got, [...want.slice(0, 32), ...rows.slice(4).flat()])) return 'The top half is blurred, but the bottom half of <code>w</code> holds the rows of the picture as it was. Copy the result of GPU 1, <code>ob[1:]</code>, into <code>w[4:]</code>.';
      return `${compare(got, want)} Rows 0 to 3 of <code>w</code> should come from <code>oa[:4]</code>, and rows 4 to 7 from <code>ob[1:]</code>.`;
    },
    refuse: oneCopy,
    again: again(blur(OTHER), 'Your picture is right, but the program is wrong for another picture. Fill <code>w</code> with the blurred rows of both GPUs.'),
    answer: JOIN,
    why: 'The bottom half went straight from GPU 1 to GPU 0, so only the whole picture crossed to the CPU.',
    pass: 'The two halves met on GPU 0, and one copy brought the picture to the CPU. The simulated GPUs show copies and values, not the time that a copy takes.',
  }, {
    id: 'blur-twice',
    title: 'Blur twice, and trade the edge rows',
    goal: `<p>A softer picture comes from a second blur of the blurred picture. Each GPU blurs its result again. The halos must hold the blurred edge rows now. The CPU has only the rows from before the blur.</p>
<p>So the GPUs trade edge rows between the two blurs. Row 3 of <code>oa</code> goes into the halo of <code>ob</code>, row 0. Row 1 of <code>ob</code> goes into the halo of <code>oa</code>, row 4. Then blur <code>oa</code> into <code>a</code>, and <code>ob</code> into <code>b</code>, and join those.</p>`,
    help: ['Each GPU needs peer access to the other one before it gets a copy. Call <code>g1.enable_peer_access(g0.handle)</code> with GPU 1 selected, and <code>g0.enable_peer_access(g1.handle)</code> with GPU 0 selected.',
      'With GPU 1 selected, <code>ob[:1].copy_to_device(oa[3:4])</code> fills the halo of <code>ob</code>. Start the second blur on GPU 1 after this copy, while GPU 1 is still selected.'],
    outline: ['on GPU 1: peer access to GPU 0, copy oa[3:4] into ob[:1], and blur ob into b', 'on GPU 0: peer access to GPU 1, copy ob[1:2] into oa[4:], and blur oa into a', 'copy a[:4] and b[1:] into w, and print it'],
    wanted: twice(PICTURE),
    explain(got) {
      const want = twice(PICTURE), zeros = Array(8).fill(0);
      if (got.length !== 64) return COUNT(got);
      if (same(got, blur(PICTURE))) return 'Output shows the picture blurred once. Blur <code>oa</code> into <code>a</code> and <code>ob</code> into <code>b</code>, and fill <code>w</code> from <code>a[:4]</code> and <code>b[1:]</code>, not from <code>oa</code> and <code>ob</code>.';
      if (same(got, twoRounds(PICTURE, (round, top, bottom) => round ? [rowsOf(PICTURE)[4], rowsOf(PICTURE)[3]] : [bottom[0], top[3]])))
        return 'The second blur used halos with the rows of the picture from before the first blur. Copy the blurred edge rows between the GPUs: <code>oa[3:4]</code> into <code>ob[:1]</code>, and <code>ob[1:2]</code> into <code>oa[4:]</code>.';
      if (same(got, twoRounds(PICTURE, (round, top, bottom) => round ? [zeros, zeros] : [bottom[0], top[3]])))
        return 'In the second blur, the halos are 0. Fill them with the blurred edge rows of the other GPU before the second blur.';
      return `${compare(got, want)} Before the second blur, each halo should get the blurred edge row of the other GPU. Then each GPU blurs its own 4 rows again, with the same <code>rows</code> and <code>first</code> as before.`;
    },
    refuse: blurTwice,
    again: again(twice(OTHER), 'Your picture is right, but the program is wrong for another picture. Check which rows go into the halos: <code>oa[3:4]</code> into <code>ob[:1]</code>, and <code>ob[1:2]</code> into <code>oa[4:]</code>.'),
    answer: TWICE,
    why: 'Between the blurs, each halo got the blurred edge row of the other GPU, so the second blur of rows 3 and 4 read the newest rows.',
    pass: 'Two GPUs blurred the picture twice and gave the same picture as one GPU. Between the two blurs, only two rows crossed between the GPUs. Programs that blur large photos on many GPUs trade their edges in the same way.',
  }],
};
