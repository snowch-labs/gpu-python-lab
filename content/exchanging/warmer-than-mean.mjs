// SPDX-License-Identifier: MIT
const X = [12, 15, 9, 20, 16, 11, 14, 23], OTHER = [8, 13, 17, 10, 12, 19, 9, 16];
const marks = (list, test = (v, mean) => v > mean) => { const mean = list.reduce((s, v) => s + v, 0) / list.length; return list.map(v => Number(test(v, mean))); };
const two = list => `x = np.array([${list.slice(0, 4).join(', ')},\n              ${list.slice(4).join(', ')}])`;
const wanted = marks(X), row = numbers => `[${numbers.join(' ')}]`, same = (a, b) => String(a) === String(b);
const program = `from numba import cuda
import numpy as np

@cuda.jit
def part(v, t):
    i = cuda.grid(1)
    cuda.atomic.add(t, 0, v[i])

@cuda.jit
def add(t, r):
    t[0] = t[0] + r[0]

@cuda.jit
def warm(v, t, out):
    i = cuda.grid(1)
    out[i] = 0
    # 3. Mark with 1 a value
    # warmer than the mean.

${two(X)}
z = np.zeros(1, np.int64)
cuda.select_device(0)
a = cuda.to_device(x[:4])
s0 = cuda.to_device(z)
part[1, 4](a, s0)
g0 = cuda.current_context()
cuda.select_device(1)
b = cuda.to_device(x[4:])
s1 = cuda.to_device(z)
part[1, 4](b, s1)
g1 = cuda.current_context()
g1.enable_peer_access(g0.handle)
q1 = cuda.device_array_like(s1)
# 1. Copy the part sum of GPU 0
# into q1.
cuda.select_device(0)
g0.enable_peer_access(g1.handle)
q0 = cuda.device_array_like(s0)
q0.copy_to_device(s1)
# 2. Add the other part sum to s0.
ma = cuda.device_array_like(a)
warm[1, 4](a, s0, ma)
cuda.select_device(1)
add[1, 1](s1, q1)
mb = cuda.device_array_like(b)
warm[1, 4](b, s1, mb)
y = ma.copy_to_host()
w = mb.copy_to_host()
print(np.concatenate((y, w)))
`;
export default {
  id: 'warmer-than-mean', kind: 'task', title: 'Warmer than the mean, on two GPUs',
  objective: 'Share the total of two GPUs, and let each GPU mark its values that are warmer than the mean.',
  intro: '<p>Eight temperatures are split over two GPUs. Each GPU adds up its half, and the GPUs share their part sums in an all-reduce, so that both hold the total. Then each GPU marks its own temperatures that are warmer than the mean of all eight: the total divided by 8.</p>',
  program,
  fix: {
    goal: `<p>The program is not finished. Write the three missing parts, so that:</p>
<ul>
<li><code>q1</code> on GPU 1 gets the part sum of GPU 0, straight from GPU 0</li>
<li><code>s0</code> on GPU 0 becomes the total, like <code>s1</code> on GPU 1 a few lines later</li>
<li><code>warm</code> gives a 1 to each value that is warmer than the mean, and a 0 to the others</li>
</ul>
<p>Output should show <code>${row(wanted)}</code>. The other lines are right already.</p>`,
    program, wanted, lines: 1, shows: row(wanted),
    again: {find: new RegExp(two(X).replace(/[[\]()]/g, '\\$&')), put: two(OTHER), wanted: marks(OTHER), words: 'The marks are right, but the program is wrong for other temperatures. Let each GPU compare its values with the mean of all eight.'},
    // Says what is still wrong, from the numbers that the program printed. A hint about one part
    // shows only when the rest of the output is right.
    explain(got) {
      if (got.length !== 8) return 'The page looks for the eight marks in Output. Leave the last line as it is.';
      const first = got.slice(0, 4), second = got.slice(4), right = [wanted.slice(0, 4), wanted.slice(4)], ones = part => part.every(k => k === 1);
      if (got.every(k => k === 0)) return 'Every mark is 0. Does <code>warm</code> compare each value with the mean, which is the total divided by 8?';
      if (ones(first) && same(second, right[1])) return 'The marks of GPU 1 are right, but GPU 0 marks all its values. So <code>s0</code> is too small: add <code>q0</code>, the part sum of GPU 1, to <code>s0</code> before the marks are made.';
      if (ones(second) && same(first, right[0])) return 'The marks of GPU 0 are right, but GPU 1 marks all its values. So <code>s1</code> is too small: <code>q1</code> should get the part sum of GPU 0.';
      if (same(got, marks(X, (v, mean) => v >= mean))) return 'Almost: a value that equals the mean is marked too. The mean here is 15, and 15 is not warmer than 15.';
      return `Some marks are not right yet. The mean of all eight values is 15, so Output should show ${row(wanted)}.`;
    },
    solution: [['    # 3. Mark with 1 a value\n    # warmer than the mean.\n', '    if v[i] * 8 > t[0]:\n        out[i] = 1\n'],
      ['# 1. Copy the part sum of GPU 0\n# into q1.\n', 'q1.copy_to_device(s0)\n\n'],
      ['# 2. Add the other part sum to s0.\n', 'add[1, 1](s0, q0)\n']],
    pass: 'Both GPUs held the total after the all-reduce, so each one could compare its own values with the mean of all eight. Only the marks went back to the CPU.',
  },
  done: 'This was the last page of the chapter “Exchanging results between GPUs”. You can give each half a halo, trade edges between two GPUs, and share one total in an all-reduce.',
};
