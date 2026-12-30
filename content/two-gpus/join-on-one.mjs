// SPDX-License-Identifier: MIT
const times = (start, stop) => Array.from({length: stop - start}, (_, k) => 3 * (start + k)), wanted = times(1, 9), row = numbers => `[${numbers.map(n => String(n).padStart(2)).join(' ')}]`;
const program = `from numba import cuda
import numpy as np

@cuda.jit
def scale(p):
    i = cuda.grid(1)
    p[i] = p[i] * 3

@cuda.jit
def join(first, second, whole):
    i = cuda.grid(1)
    whole[i] = first[i]
    # 3. Put the values of second
    # after those of first.


v = np.arange(1, 9)
cuda.select_device(0)
a = cuda.to_device(v[:4])
scale[1, 4](a)
g0 = cuda.current_context()
cuda.select_device(1)
# 1. Copy the second half of v
# to GPU 1 as b, and scale it.


g1 = cuda.current_context()
g1.enable_peer_access(g0.handle)
c = cuda.device_array_like(a)
# 2. Copy a straight into c.

zeros = np.zeros(8, np.int64)
whole = cuda.to_device(zeros)
join[1, 4](c, b, whole)
print(whole.copy_to_host())
`;
const same = (a, b) => String(a) === String(b);
export default {
  id: 'join-on-one', kind: 'task', title: 'Join the halves on one GPU',
  objective: 'Split the work over two GPUs, and join the result on GPU 1 without the CPU.',
  intro: '<p>A program multiplies eight values by 3, on two GPUs. GPU 0 does the first half, and GPU 1 the second half. Then GPU 1 joins both halves into one array, <code>whole</code>. The values of GPU 0 come to GPU 1 straight, with peer access, so that only the joined result goes back to the CPU.</p>',
  program,
  fix: {
    goal: `<p>The program is not finished. Write the three missing parts, so that:</p>
<ul>
<li>GPU 1 gets the second half of <code>v</code> as <code>b</code>, and multiplies it by 3</li>
<li><code>c</code> on GPU 1 gets the values of <code>a</code>, straight from GPU 0</li>
<li>the kernel <code>join</code> puts the four values of <code>second</code> after the four values of <code>first</code></li>
</ul>
<p>Output should show <code>${row(wanted)}</code>. The other lines are right already.</p>`,
    program, wanted, lines: 1, shows: row(wanted),
    again: {find: /np\.arange\(1, 9\)/, put: 'np.arange(4, 12)', wanted: times(4, 12), words: 'The numbers are right, but the program is wrong for other values. Let each GPU work on its own half of <code>v</code>.'},
    // Says what is still wrong, from the numbers that the program printed. A hint about one part
    // shows only when the rest of the output is right.
    explain(got) {
      if (got.length !== 8) return 'The page looks for the eight numbers of <code>whole</code> in Output. Leave the last line as it is.';
      const first = got.slice(0, 4), second = got.slice(4), right = [wanted.slice(0, 4), wanted.slice(4)];
      if (same(second, right[1]) && first.every(k => k === 0)) return 'The last four numbers are right, and the first four are 0. These are the values that the simulated GPU gives a new array, so <code>c</code> got no values from <code>a</code>. Copy <code>a</code> into <code>c</code>.';
      if (same(first, right[0]) && second.every(k => k === 0)) return 'The first four numbers are right, and the last four are 0. Let each thread of <code>join</code> also put a value of <code>second</code> in <code>whole</code>, four places further on.';
      if (same(first, right[0]) && same(second, wanted.slice(4).map(k => k / 3))) return 'The first four numbers are right. The last four are the second half of <code>v</code>, but not multiplied by 3. Start <code>scale</code> on GPU 1 with <code>b</code>.';
      if (same(first, right[0]) && same(second, right[0])) return 'The last four numbers repeat the first four. They should be the second half of <code>v</code>, multiplied by 3. Look at what part 1 copies to GPU 1, and at what part 3 puts in <code>whole</code>.';
      return `Some numbers are not right yet. <code>whole</code> should hold the eight values of <code>v</code> in their order, each multiplied by 3: ${row(wanted)}.`;
    },
    solution: [['    # 3. Put the values of second\n    # after those of first.\n\n', '    whole[i + 4] = second[i]\n\n\n'],
      ['# 1. Copy the second half of v\n# to GPU 1 as b, and scale it.\n\n', 'b = cuda.to_device(v[4:])\nscale[1, 4](b)\n\n'],
      ['# 2. Copy a straight into c.\n', 'c.copy_to_device(a)\n']],
    pass: 'Each GPU multiplied its half, and GPU 1 joined both halves. The values of GPU 0 crossed to GPU 1 once, straight, and only the joined result went back to the CPU.',
  },
  done: 'This was the last page of the chapter “Two GPUs, two memories”. You can select a GPU, split work over two GPUs, and copy from one GPU straight into the other.',
};
