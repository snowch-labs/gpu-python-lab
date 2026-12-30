// SPDX-License-Identifier: MIT
// A kernel that gives the right number from the start. Each step makes it do less, and the counts below
// Output show it. The checks refuse a program that is right but does not do the step yet.
const DATA = `for k in range(64):
    for h in range(8):
`;
const tail = (shape, type, store, launch) => `
a = np.zeros(${shape}, np.${type})
${DATA}        ${store} = k % 10 + h % 2
t = cuda.to_device(a)
zero = np.zeros(1, np.int32)
out = cuda.to_device(zero)
warm[${launch}](t, out)
print(out.copy_to_host())
`;
const kernel = read => `@cuda.jit
def warm(t, out):
    i = cuda.grid(1)
    s = 0.0
    for h in range(8):
        s += ${read}
    if s / 8 > 5:
        cuda.atomic.add(out, 0, 1)
`;
const HEAD = 'from numba import cuda\nimport numpy as np\n\n';
const GIVEN = HEAD + kernel('t[i, h]') + tail('(64, 8)', 'float64', 'a[k, h]', '8, 8');
const FULL = HEAD + kernel('t[i, h]') + tail('(64, 8)', 'float64', 'a[k, h]', '2, 32');
const ROWS = HEAD + kernel('t[h, i]') + tail('(8, 64)', 'float64', 'a[h, k]', '2, 32');
const NARROW = HEAD + kernel('t[h, i]') + tail('(8, 64)', 'float32', 'a[h, k]', '2, 32');
const SHUFFLE = `${HEAD}ALL = 0xffffffff

@cuda.jit
def warm(t, out):
    i = cuda.grid(1)
    s = 0.0
    for h in range(8):
        s += t[h, i]
    v = 0
    if s / 8 > 5:
        v = 1
    step = 16
    while step > 0:
        v += cuda.shfl_down_sync(
            ALL, v, step)
        step //= 2
    if cuda.threadIdx.x % 32 == 0:
        cuda.atomic.add(out, 0, v)
${tail('(8, 64)', 'float32', 'a[h, k]', '2, 32')}`;

// A sensor counts when the mean of its 8 readings is above 5: k % 10 + 0.5 with the readings of the page.
const count = extra => Array.from({length: 64}, (_, k) => k % 10 + extra).filter(mean => mean > 5).length;
const WANTED = [count(.5)], OTHER = [count(1.5)];
const again = words => ({find: /= k % 10 \+ h % 2\n/, put: '= k % 10 + h % 2 * 3\n', wanted: OTHER, words});
const AGAIN = 'The count is right, but the program is wrong for other readings. Let the kernel count from the readings in <code>t</code>.';
function explain(got) {
  if (got.length !== 1) return 'The page looks for one whole number on the last line of Output. Leave that line as it is.';
  if (got[0] === WANTED[0]) return '';
  if (got[0] === 0) return 'Output shows 0, so no sensor was counted. Is the kernel started, and does each thread read the 8 readings of its own sensor and count it when their mean is above 5?';
  return `Output shows ${got[0]}, and ${WANTED[0]} sensors have a mean above 5. Are the readings put in the array as the program gave them, and does each of the 64 threads look at the 8 readings of its own sensor?`;
}
const launch = source => /warm\[\s*(\w+)\s*,\s*(\w+)\s*\]/.exec(source);
const FULL_WARPS = source => { const l = launch(source); return l && (l[1] !== '2' || l[2] !== '32') ? 'Start 2 blocks of 32 threads, so that each block fills one warp.' : ''; };
const BY_HOUR = source => /np\.zeros\(\(\s*64\s*,\s*8\s*\)/.test(source) ? 'The array still has one row for each sensor. Give it one row for each reading: 8 rows of 64.'
  : /t\[\s*i\s*,/.test(source) ? 'Thread <code>i</code> still reads row <code>i</code>, with a stride. Let it read row <code>h</code>.' : '';
const NARROW_NUMBERS = source => /float64/.test(source) ? 'Some numbers still take 8 bytes. Let the array hold <code>np.float32</code>.' : '';
const counts = columns => ({intro: 'What the simulated GPU counted for each line of the kernel. Run again after a change to see what it saves.', columns, open: true, summary: 'Counts of each line of the kernel'});

export default {
  id: 'slow-kernel',
  part: 1,
  pictures: false,
  title: 'A slow kernel',
  objective: 'Make a slow kernel do less in four steps, and show with counts that it does.',
  intro: `<p>64 sensors each sent 8 readings. The kernel counts the sensors whose mean reading is above 5. It gives the right number from the start, but it does much more work than it needs.</p>
<p>In this project you make it do less, in four steps. The number in Output stays the same. Below Output, the counts of each line show what each change saves. Each step begins with your program from the step before.</p>
<p>The project is optional. It uses what the chapters “Fewer trips to memory” and “Read once and fill the warps” showed. All counts are what the simulated GPU counted, not times.</p>`,
  finished: {
    text: `Your finished kernel counts the same ${WANTED[0]} sensors with full warps, reads neighbours of 4 bytes, and makes only one addition to the GPU’s memory for each warp.`,
  },
  steps: [{
    id: 'full-warps',
    title: 'Full warps',
    goal: '<p>The kernel starts in 8 blocks of 8 threads. Each block takes a warp of its own, so each warp is only a quarter full. Start it with blocks of 32 threads, and just enough blocks for 64 sensors. Look at the warp steps of each line before and after.</p>',
    help: ['How many blocks of 32 threads hold 64 sensors?', 'The launch is <code>warm[blocks, threads]</code>: 2 blocks of 32.'],
    outline: ['start warm with 2 blocks of 32 threads'],
    program: GIVEN,
    wanted: WANTED,
    explain,
    refuse: FULL_WARPS,
    again: again(AGAIN),
    counts: counts(['warpSteps']),
    answer: FULL,
    why: 'Two full warps do the work of the 8 quarter warps.',
    pass: 'Each line now takes the warp steps of 2 warps, where it took those of 8.',
  }, {
    id: 'by-reading',
    title: 'Read neighbours',
    goal: '<p>The array has one row for each sensor, so in each step of the loop the threads of a warp read with a stride. Give the array one row for each reading, 8 rows of 64, and let thread <code>i</code> read row <code>h</code>. Look at the requests of line 9 before and after.</p>',
    help: ['In the array with one row for each reading, where is reading <code>h</code> of sensor <code>k</code>? Change the place where the array is filled too.', 'Three places change: <code>np.zeros((8, 64), ...)</code>, <code>a[h, k]</code> where the array is filled, and <code>t[h, i]</code> in the kernel.'],
    outline: ['make a with 8 rows of 64', 'fill a[h, k]', 'read t[h, i] in the loop'],
    wanted: WANTED,
    explain,
    refuse: source => FULL_WARPS(source) || BY_HOUR(source),
    again: again(AGAIN),
    counts: counts(['requests']),
    answer: ROWS,
    why: 'In each step of the loop a warp now reads 32 neighbours in row <code>h</code>.',
    pass: 'Line 9 now asks for pieces that the threads of a warp share.',
  }, {
    id: 'narrow',
    title: 'Numbers of 4 bytes',
    goal: '<p>The readings are whole numbers up to 10, so <code>np.float64</code> is more exact than needed. Let the array hold numbers of 4 bytes. Look at the requests of line 9 again.</p>',
    help: ['Which line says how many bytes each reading takes?', 'Change <code>np.float64</code> to <code>np.float32</code> where the array is made.'],
    outline: ['make a with np.float32'],
    wanted: WANTED,
    explain,
    refuse: source => FULL_WARPS(source) || BY_HOUR(source) || NARROW_NUMBERS(source),
    again: again(AGAIN),
    counts: counts(['requests']),
    answer: NARROW,
    why: 'Numbers of 4 bytes need half the pieces of numbers of 8 bytes.',
    pass: 'Line 9 makes half the requests of the step before.',
  }, {
    id: 'one-addition',
    title: 'One addition for each warp',
    goal: '<p>Each thread of a warm sensor adds 1 to <code>out[0]</code> by itself. Let each warp count its warm sensors first. Each thread holds 1 or 0 in <code>v</code>. <code>cuda.shfl_down_sync(ALL, v, step)</code> gives each thread the <code>v</code> of the thread <code>step</code> places further on in its warp, so the warp can add up <code>v</code> in rounds. Then one thread of each warp adds the count of its warp to <code>out[0]</code>. Define <code>ALL = 0xffffffff</code> above the kernel.</p>',
    help: ['Which thread holds the count of the whole warp after the 5 rounds? Only that one should add to <code>out[0]</code>.', 'After the loop over the readings: <code>v = 0</code>, then <code>v = 1</code> when the mean is above 5. Add up <code>v</code> in rounds with <code>step</code> 16, 8, 4, 2, 1. Then the thread with <code>cuda.threadIdx.x % 32 == 0</code> adds <code>v</code>.'],
    outline: ['ALL = 0xffffffff above the kernel', 'v is 1 for a warm sensor, else 0', 'a loop that adds cuda.shfl_down_sync(ALL, v, step) to v, with step 16, 8, 4, 2, 1', 'one thread of each warp adds v to out[0]'],
    wanted: WANTED,
    explain(got) {
      if (got.length === 1 && got[0] > WANTED[0]) return `Output shows ${got[0]}, more than the ${WANTED[0]} warm sensors. Is <code>v</code> 1 for a warm sensor and 0 for the others? And does only one thread of each warp add to <code>out[0]</code>: the one with <code>cuda.threadIdx.x % 32 == 0</code>?`;
      if (got.length === 1 && got[0] === 0) return 'Output shows 0, so no sensor was counted. Is <code>v</code> 1 for a warm sensor, and does one thread of each warp add <code>v</code> to <code>out[0]</code>?';
      if (got.length === 1) return `Output shows ${got[0]}, fewer than the ${WANTED[0]} warm sensors. Does thread 0 of each warp hold the count of the whole warp after rounds with <code>step</code> 16, 8, 4, 2 and 1?`;
      return explain(got);
    },
    refuse(source) {
      const earlier = FULL_WARPS(source) || BY_HOUR(source) || NARROW_NUMBERS(source);
      if (earlier) return earlier;
      if (!/cuda\.shfl_down_sync/.test(source)) return 'Let each warp add up its count with <code>cuda.shfl_down_sync</code> first.';
      if (/atomic\.add\(\s*out\s*,\s*0\s*,\s*1\s*\)/.test(source)) return 'Each warm sensor still adds 1 to <code>out[0]</code> by itself. Let one thread of each warp add the count of its warp.';
      return '';
    },
    again: again(AGAIN),
    counts: counts(['warpSteps', 'requests']),
    answer: SHUFFLE,
    why: 'The warp passes the counts from thread to thread, and thread 0 of each warp adds the total once.',
    pass: `Your kernel counts the same ${WANTED[0]} sensors, and only 2 additions go to <code>out[0]</code>, one for each warp.`,
  }],
};
