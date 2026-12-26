// SPDX-License-Identifier: MIT
const means = high => [0, 1, 2, 3].map(k => k % 4 + high / 2);
const wanted = means(2), program = `from numba import cuda
import numpy as np

@cuda.jit
def mean(t, out):
    i = cuda.grid(1)
    s = 0.0
    for h in range(8):
        s += t[i, h]
    # The mean is still
    # missing.
    out[i] = s

a = np.zeros((32, 8), np.float64)
for k in range(32):
    for h in range(8):
        a[k, h] = k % 4 + h % 2 * 2
t = cuda.to_device(a)
zeros = np.zeros(32, np.float64)
out = cuda.to_device(zeros)
mean[1, 32](t, out)
print(out.copy_to_host()[:4])
`;
export default {
  id: 'hourly-means', kind: 'task', title: 'The mean of each thermometer',
  objective: 'Find the mean temperature of 32 thermometers, with few requests to memory.',
  intro: '<p>32 thermometers each wrote down a temperature every hour for 8 hours. One thread works for each thermometer. Output shows the results of the first four thermometers.</p>',
  program,
  fix: {
    goal: `<p>The program is not finished. Change it, so that:</p>
<ul>
<li>thread <code>i</code> finds the mean of thermometer <code>i</code> over the 8 hours</li>
<li>the array has one row for each hour, so that the warp reads neighbours in each step of the loop</li>
<li>every number takes 4 bytes</li>
</ul>`,
    program, wanted, shows: `[${wanted.map(n => n + '.').join(' ')}]`,
    again: {find: /= k % 4 \+ h % 2 \* 2/, put: '= k % 4 + h % 2 * 6', wanted: means(6), words: 'The four means are right, but the program is wrong for other temperatures. Let the kernel work with the numbers in <code>t</code>.'},
    // Says what is still wrong, from the numbers that the program printed.
    explain(got) {
      if (got.length !== 4) return 'The page looks for four whole numbers on the last line of Output. A mean with a part after the point is not right yet: each mean is the sum of the 8 hours divided by 8.';
      if (got.every((n, i) => n === wanted[i] * 8)) return 'Output shows the sum of the 8 hours of each thermometer. The mean is that sum divided by 8.';
      return got.every((n, i) => n === wanted[i]) ? '' : 'Output does not show the means yet. In the array with one row for each hour, thermometer <code>i</code> at hour <code>h</code> is in row <code>h</code>, place <code>i</code>. Store it there too, where the array is filled.';
    },
    refuse(source) {
      if (/float64/.test(source)) return 'Some numbers still take 8 bytes. Make every array hold <code>np.float32</code>.';
      if (/np\.zeros\(\(\s*32\s*,\s*8\s*\)/.test(source)) return 'The array still has one row for each thermometer. Give it one row for each hour: 8 rows of 32.';
      if (/t\[\s*i\s*,/.test(source)) return 'Thread <code>i</code> still reads row <code>i</code>, with a stride. Let it read row <code>h</code>.';
      return '';
    },
    solution: [['        s += t[i, h]\n    # The mean is still\n    # missing.\n    out[i] = s', '        s += t[h, i]\n    out[i] = s / 8\n\n'], ['a = np.zeros((32, 8), np.float64)', 'a = np.zeros((8, 32), np.float32)'], ['        a[k, h] = k', '        a[h, k] = k'], ['zeros = np.zeros(32, np.float64)', 'zeros = np.zeros(32, np.float32)']],
    pass: 'In each step of the loop the warp now reads 32 neighbours of 4 bytes: 4 requests, where the first program made 32. Sensors, sales and pictures are often stored like this, one row for each moment.',
  },
  done: 'This was the last page of the chapter "Fewer trips to memory". You can arrange data so that a warp reads it with few requests.',
};
