// SPDX-License-Identifier: MIT
import {kernelsOf, number} from '../cycles.mjs';

// The text of a kernel, without comments and spaces at the ends of lines.
const kernel = (source, name) => new RegExp(`^def ${name}\\([^]*?(?=\\n\\S|$(?![^]))`, 'm').exec(source.replace(/[ \t]*#.*$/gm, '').replace(/[ \t]+$/gm, ''))?.[0].replace(/\n+/g, '\n').trim();

const program = `from numba import cuda
import numpy as np

@cuda.jit
def before(a, out):
    i = cuda.grid(1)
    out[i] = 0
    for k in range(8):
        out[i] += a[k, i]

@cuda.jit
def after(a, out):
    i = cuda.grid(1)
    # Keep the sum in s.
    out[i] = 0
    for k in range(8):
        out[i] += a[k, i]

n = 32
v = np.ones((8, n), np.int32)
x = np.zeros(n, np.int32)
old = cuda.to_device(x)
new = cuda.to_device(x)
a = cuda.to_device(v)
before[1, n](a, old)
# Copy v again here.
after[1, n](a, new)
print(old.copy_to_host().sum())
print(new.copy_to_host().sum())
`;
export default {
  id: 'before-and-after', kind: 'task', title: 'Before and after',
  objective: 'Improve a kernel, and show with a fair comparison that the new version is better.',
  intro: `<p>Each thread adds up the 8 readings of one sensor. The kernel <code>before</code> keeps its sum in <code>out[i]</code>, so it stores a new sum in memory in each round.</p>
<p>The kernel <code>after</code> is still the same as <code>before</code>. The page counts the <strong>cycles</strong> of both launches in its model GPU, the ticks of the GPU’s clock.</p>`,
  program,
  fix: {
    goal: `<p>Make <code>after</code> better, and make the comparison fair:</p>
<ul>
<li>The real job has 1,024 sensors, with one thread for each. Compare at that size.</li>
<li>Both launches should read a fresh copy of the readings in <code>v</code>, which no launch has read before.</li>
<li><code>after</code> should keep the sum in a variable of the thread, and store it in <code>out[i]</code> once, at the end.</li>
</ul>
<p>Leave <code>before</code> as it is. The last two lines of Output show the sum of all sensors, once for each kernel.</p>`,
    program, wanted: [8192, 8192], shows: '8192\n8192', lines: 2,
    cycles: {
      cards: [{picture: 'bars', launches: [0, 1], title: 'Both versions'}],
      judge(launches, source) {
        if (launches.length !== 2) return `The program has ${launches.length} ${launches.length === 1 ? 'launch' : 'launches'}. Start <code>before</code> once and <code>after</code> once.`;
        if (kernel(source, 'before') !== kernel(program, 'before')) return 'The kernel <code>before</code> is not the given one any more. Leave it as it is, so that the comparison shows what your change does.';
        const names = kernelsOf(source, 2), last = names.indexOf('after') === 0 ? 0 : 1, now = launches[last], old = launches[1 - last];
        if (names.length && !(names.includes('before') && names.includes('after'))) return 'Start <code>before</code> once and <code>after</code> once.';
        if (old.blockCount !== now.blockCount || old.warps.length !== now.warps.length) return 'The two launches do not have the same blocks and threads. A fair comparison starts both kernels in the same way.';
        // The readings are 1,024 pieces of 32 bytes. A launch that finds them in the cache misses far fewer.
        if (launches[1].caches.l2.misses < 900) return 'The second launch finds its readings in a cache, a small store near the cores, because the first launch has read them. Copy <code>v</code> to the GPU again before the second launch.';
        // The cycles hardly show one more store, but the program does.
        if (/\bout\s*\[[^\]]*\]\s*\+=/.test(kernel(source, 'after') ?? '')) return 'The kernel <code>after</code> still adds to <code>out[i]</code>. Let the thread keep its sum in a variable, and store it once, after the loop, with a plain <code>=</code>.';
        if (now.cycles > old.cycles * .93) return `The comparison is fair now. But <code>after</code> takes ${number(now.cycles)} cycles and <code>before</code> takes ${number(old.cycles)}, so there is more to gain. Let the thread keep its sum in a variable, and store it in <code>out[i]</code> only once, after the loop.`;
        return '';
      },
    },
    again: {find: /np\.ones\(\(8, n\), np\.int32\)/, put: 'np.ones((8, n), np.int32) * 3', wanted: [24576, 24576], words: 'Output shows the wanted numbers, but not from the readings. The page put 3 in every place, and Output was wrong.'},
    // Says what is still wrong, from the numbers that the program printed.
    explain(got) {
      if (got.length !== 2) return 'The page looks for two numbers in the last two lines of Output, one for each kernel. Leave these lines as they are.';
      if (got[0] !== got[1]) return `The two kernels do not give the same: ${got[0]} and ${got[1]}. Only a version with the same result can be compared. Does <code>after</code> add all 8 readings, and store the sum?`;
      if (got[0] === 256) return 'Both sums are 256, so the program still compares with 32 sensors. The real job has 1,024.';
      return `Both kernels give ${got[0]}. With 1,024 sensors and 8 readings of 1, the sum is 8192.`;
    },
    solution: [['    # Keep the sum in s.\n    out[i] = 0\n    for k in range(8):\n        out[i] += a[k, i]', '    s = 0\n    for k in range(8):\n        s += a[k, i]\n    out[i] = s'], ['n = 32', 'n = 1024'], ['# Copy v again here.', 'a = cuda.to_device(v)']],
    pass: 'Same result, same threads, same start, at the size of the real job. Now the cycles show that <code>after</code> is better in this model GPU.',
  },
  done: 'This was the last page of the chapter "Comparing two programs fairly". You can find out what holds a kernel back, and show that a change makes it better.',
};
