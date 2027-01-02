// SPDX-License-Identifier: MIT
const HOURS = ['7, 6, 5, 5, 6, 8, 11, 14', '17, 19, 21, 23, 24, 24, 22, 20', '18, 16, 14, 12, 11, 10, 9, 8', '8, 7, 7, 6, 7, 9, 12, 16', '19, 22, 25, 27, 28, 27, 25, 23', '20, 18, 15, 13, 12, 11, 10, 9'];
const numbers = rows => rows.join().split(',').map(Number), kinds = rows => numbers(rows).reduce((sums, t) => sums.with(Math.min(Math.trunc(t / 10), 2), sums[Math.min(Math.trunc(t / 10), 2)] + 1), [0, 0, 0]);
const OTHER = '3, 4, 5, 6, 7, 21, 34, 13', wanted = kinds(HOURS), program = `from numba import cuda
import numpy as np

@cuda.jit
def count(temps, out):
    i = cuda.grid(1)
    if i < temps.size:
        t = temps[i]
        if t < 10:
            k = 0
        else:
            k = 1
        # For a warm hour,
        # k should be 2.
        out[k] += 1

hours = np.array([
${HOURS.map(row => '  ' + row + ',').join('\n')}
])
zeros = np.zeros(3, np.int32)
temps = cuda.to_device(hours)
out = cuda.to_device(zeros)
count[2, 8](temps, out)
print(out.copy_to_host())
`;
const NAMES = ['cold', 'mild', 'warm'];
export default {
  id: 'warm-hours', kind: 'task', title: 'Count cold, mild and warm hours',
  objective: 'Sort the hours of two days by their temperature, and count them.',
  intro: '<p>A weather station wrote down the temperature every hour for two days. That makes 48 numbers, and none is below 0. The array <code>out</code> has three places: place 0 is for cold hours, place 1 for mild hours and place 2 for warm hours.</p>',
  program,
  fix: {
    goal: `<p>The program is not finished. Change it, so that:</p>
<ul>
<li>the kernel looks at all 48 hours</li>
<li>an hour below 10 degrees counts as cold, and an hour with 20 degrees or more counts as warm. All other hours are mild</li>
<li>no hour gets lost</li>
<li>the threads of a warp take the same way: work out <code>k</code> without an <code>if</code>. Only the test that a thread has an hour stays</li>
</ul>`,
    // A thread works out its kind without an if, so that the threads of a warp take the same way. Only the test of i
    // against the size of the array stays, in any of its usual forms. Strings, comments and the CPU's lines do not count.
    refuse(source) {
      const kernel = source.match(/@cuda\.jit[^\n]*\n\s*def [^\n]*\n((?:[ \t]+[^\n]*\n|[ \t]*\n)*)/)?.[1] ?? source;
      const bounds = /^\s*if\s*\(?\s*(?:i\s*(?:<|>=)\s*[\w.()[\]]+|[\w.()[\]]+\s*(?:>|<=)\s*i)\s*\)?\s*:/;
      const left = kernel.split('\n').map(line => line.replace(/(['"]).*?\1/g, '').replace(/#.*/, '').replace(bounds, ''));
      return left.some(line => /\b(el)?if\b/.test(line)) ? 'The kernel still has an <code>if</code> for the kind of an hour, so the threads of a warp take different ways. Work out <code>k</code> without an <code>if</code>. <code>t // 10</code> is 0 for a cold hour, 1 for a mild one, and 2 or more for a warm one. <code>min</code> gives the smaller of two numbers.' : '';
    },
    program, wanted, shows: `[${wanted.map(n => String(n).padStart(2)).join(' ')}]`,
    again: {find: new RegExp(HOURS[3]), put: OTHER, wanted: kinds(HOURS.with(3, OTHER)), words: 'Output was right for these hours, but wrong for other ones. The page put other hours in <code>temps</code>, and one of them has 34 degrees. Let the kernel count the hours in <code>temps</code>, and count an hour of 30 degrees or more as warm.'},
    // Says what is still wrong, from the numbers that the program printed.
    explain(got) {
      if (got.length !== 3) return 'The page looks for three numbers in Output. Leave the last line as it is.';
      const sum = got[0] + got[1] + got[2];
      if (sum < 48) return `The three counts add up to ${sum}, and there are 48 hours. Do enough threads start? And what happens when several threads change the same count?`;
      if (sum > 48) return `The three counts add up to ${sum}, and there are only 48 hours. Each thread should count its own hour once, and a thread without an hour should count nothing.`;
      if (String([...got].sort()) === String([...wanted].sort()) && String(got) !== String(wanted)) return 'The three numbers are right, but they stand in the wrong places. Place 0 is for cold hours, place 1 for mild hours and place 2 for warm hours.';
      if (!got[2]) return 'All 48 hours are counted. Next, let the warm hours count in place 2.';
      const wrong = got.findIndex((n, i) => n !== wanted[i]);
      return wrong < 0 ? '' : `All 48 hours are counted, but Output has ${got[wrong]} ${NAMES[wrong]} hours, and there are ${wanted[wrong]}. An hour with exactly 10 degrees is mild, and one with exactly 20 degrees is warm.`;
    },
    race: 'On a real GPU this program could lose some of the changes. Several threads change the same place with <code>+=</code>. The simulated GPU runs one block after another, so the fault does not show here.',
    solution: [['        if t < 10:\n            k = 0\n        else:\n            k = 1\n        # For a warm hour,\n        # k should be 2.', '        # t // 10 is 0 for a\n        # cold hour, 1 for a mild\n        # one, and 2 or more for\n        # a warm one.\n        k = t // 10\n        k = min(k, 2)'], ['out[k] += 1', 'cuda.atomic.add(out, k, 1)'], ['count[2, 8](temps, out)', 'count[6, 8](temps, out)']],
    pass: 'Your threads sorted 48 hours into three kinds, and counted them all in one launch. Each thread worked out its kind on the same lines, so a warp could take different ways only at the test of <code>i</code>. Programs count the colours of a photo in the same way.',
  },
  done: 'This was the last page of the chapter “Threads side by side”. You can let threads count together without a loss, and you know when some of them wait.',
};
