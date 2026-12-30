// SPDX-License-Identifier: MIT
import {barrierFault, sharedName} from '../barriers.mjs';
const DAYS = ['6, 5, 4, 9, 15, 18, 14, 9', '8, 7, 7, 11, 13, 12, 9, 5', '2, 1, 0, 4, 9, 11, 8, 5'], OTHER = '1, 1, 2, 2, 3, 3, 2, 2';
const less = rows => rows.flatMap(row => { const day = row.split(',').map(Number), mean = Math.floor(day.reduce((a, b) => a + b) / 8); return day.map(t => t - mean); });
const wanted = less(DAYS), program = `from numba import cuda
import numpy as np

@cuda.jit
def compare(a, out):
    s = cuda.shared.array(
        1, np.int64)
    i = cuda.grid(1)
    t = cuda.threadIdx.x
    # 1. Set the total to 0.


    cuda.syncthreads()
    # 2. Add a[i] to the total.


    mean = s[0] // 8
    out[i] = a[i] - mean

temps = np.array([
${DAYS.map(row => '  ' + row + ',').join('\n')}
])
a = cuda.to_device(temps)
zeros = np.zeros(24, np.int64)
out = cuda.to_device(zeros)
compare[1, 8](a, out)
days = out.copy_to_host()
print(days.reshape(3, 8))
`;
const shows = `[${[0, 8, 16].map(k => `[${wanted.slice(k, k + 8).map(n => String(n).padStart(2)).join(' ')}]`).join('\n ')}]`;
export default {
  id: 'warmer-than-average', kind: 'task', title: 'Warmer than the mean of its day',
  objective: 'Work out the mean of each day, and compare every temperature with it.',
  intro: '<p>A weather station wrote down eight temperatures on each of three days. How much warmer or colder than the mean (the average) of its day was each of them? To find out, a thread needs the numbers of its whole day. So each day gets one block.</p>',
  program,
  fix: {
    goal: `<p>The program is not finished. Change it, so that:</p>
<ul>
<li>every day has a block with eight threads</li>
<li>the total of each day in <code>s[0]</code> starts at 0</li>
<li>each thread adds its own temperature to the total of its day</li>
<li>no thread uses the total before it is ready</li>
</ul>
<p>The lines that work out <code>mean</code> and <code>out[i]</code> are right already.</p>`,
    program, wanted, shows,
    again: {find: new RegExp(DAYS[1]), put: OTHER, wanted: less(DAYS.with(1, OTHER)), words: 'The numbers are right, but the program is wrong for other temperatures. Let each block add up its own eight numbers from <code>a</code>.'},
    // Says what is still wrong, from the numbers that the program printed.
    explain(got) {
      if (got.length !== 24) return 'The page looks for 24 numbers in Output. Leave the last lines as they are.';
      const row = k => got.slice(8 * k, 8 * k + 8), right = k => String(row(k)) === String(wanted.slice(8 * k, 8 * k + 8));
      const start = DAYS.map(day => day.split(',').map(Number));
      if (right(0) && row(1).every(n => !n) && row(2).every(n => !n)) return 'The first day is right. The other two rows hold only 0, because no thread worked on them. How many blocks does the program start?';
      if (right(0)) return 'The first day is right, but another day is not. Does each block set its own total to 0, before any thread adds?';
      if ([0, 1, 2].every(k => row(k).every((n, i) => n === start[k][i] || !n))) return 'The numbers are the temperatures themselves, so the mean was 0. Let each thread add its temperature to the total.';
      return 'The means are not right yet. A total has to start at 0, and all eight threads of the day have to add their number once.';
    },
    refuse(source) {
      const name = sharedName(source);
      if (name && new RegExp(`\\b${name}\\[[^\\]\\n]*\\]\\s*\\+=`).test(source.replace(/#.*/g, ''))) return 'The program adds to shared memory with <code>+=</code>. When several threads do this, some numbers can get lost. Let each thread add its own number with <code>cuda.atomic.add</code>.';
      return {
        inside: 'A barrier stands inside an <code>if</code> or a loop, so some threads can skip it.',
        'before-add': 'No barrier stands between the line that sets the total to 0 and the line that adds. The simulated GPU can still give the right numbers, but on a real GPU a thread may add before the 0 is there.',
        'before-read': 'No barrier stands between the line that adds and the first line that reads the total. The simulated GPU can still give the right numbers, but on a real GPU a thread may read before all have added.',
      }[barrierFault(source, name)] ?? '';
    },
    solution: [['    # 1. Set the total to 0.\n\n', '    if t == 0:\n        s[0] = 0\n'], ['    # 2. Add a[i] to the total.\n\n', '    cuda.atomic.add(s, 0, a[i])\n    cuda.syncthreads()\n'], ['compare[1, 8](a, out)', 'compare[3, 8](a, out)']],
    pass: 'Each block worked out the mean of its day, and every thread compared its own temperature with it. Programs compare the pixels of a picture with their neighbours in the same way.',
  },
  done: 'This was the last page of the chapter “Threads that work together”. You can let threads work together in shared memory, and make them wait at the right place.',
};
