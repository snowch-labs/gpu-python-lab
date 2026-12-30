// SPDX-License-Identifier: MIT
const program = `from numba import cuda
import numpy as np

ALL = 0xffffffff

@cuda.jit
def total(a, out):
    i = cuda.grid(1)
    # Each warp should add
    # up its 32 numbers
    # with shuffles first.
    # Then one thread of
    # each warp adds the
    # warp's total to
    # out[0].
    cuda.atomic.add(out, 0, a[i])

a = np.full(256, 2, np.float32)
a = cuda.to_device(a)
zero = np.zeros(1, np.float32)
out = cuda.to_device(zero)
total[16, 16](a, out)
print(out.copy_to_host())
`;
export default {
  id: 'one-sum', kind: 'task', title: 'One sum with few additions',
  objective: 'Add up 256 numbers with full warps, shuffles and one addition to memory for each warp.',
  intro: '<p>The kernel adds up 256 numbers in <code>out[0]</code>. Each thread adds its number there with <code>cuda.atomic.add</code>, one after the other: 256 additions to one place. And each block has only 16 threads.</p>',
  program,
  fix: {
    goal: `<p>Output is right, but the kernel does much more work than it needs. Change it, so that:</p>
<ul>
<li>each block has 128 threads, and there are just enough blocks for 256 numbers</li>
<li>each warp adds up its 32 numbers with <code>cuda.shfl_down_sync</code></li>
<li>one thread of each warp adds the total of its warp to <code>out[0]</code>, so that only 8 additions go there</li>
</ul>`,
    program, wanted: [512], shows: '[512.]',
    // Not all numbers alike, so that a thread that is not the first of its warp cannot hold the right total by chance.
    again: {find: /a = cuda\.to_device\(a\)/, put: 'a[32] = 9\na[48] = 5\na = cuda.to_device(a)', wanted: [522], words: 'The sum is right, but the program is wrong when some numbers are different. The page put 9 in <code>a[32]</code> and 5 in <code>a[48]</code>, and the sum was wrong. Let thread 0 of each warp add the whole total of its warp.'},
    // Says what is still wrong, from the numbers that the program printed.
    explain(got) {
      if (got.length !== 1) return 'The page looks for one whole number on the last line of Output. Leave that line as it is.';
      if (got[0] === 0) return 'Output shows 0, so nothing was added to <code>out[0]</code>. Is the kernel started, and does one thread of each warp add the total of its warp to <code>out[0]</code>?';
      if (got[0] < 512) return `Output shows ${got[0]}, and the sum is 512. Do all 8 warps add their total? One thread of each warp should add: the one with <code>cuda.threadIdx.x % 32 == 0</code>. <code>cuda.threadIdx.x == 0</code> is only the first thread of each block. And does that thread hold the whole total of its warp after the 5 rounds?`;
      return `Output shows ${got[0]}, and the sum is 512. Only one thread of each warp should add to <code>out[0]</code>: the one with <code>cuda.threadIdx.x % 32 == 0</code>.`;
    },
    refuse(source) {
      const launch = /total\[\s*(\w+)\s*,\s*(\w+)\s*\]/.exec(source);
      if (launch && (launch[2] !== '128' || launch[1] !== '2')) return 'Start 2 blocks of 128 threads: just enough for 256 numbers, in full warps.';
      if (!/cuda\.shfl_down_sync/.test(source)) return 'Let each warp add up its 32 numbers with <code>cuda.shfl_down_sync</code> first.';
      if (/atomic\.add\(\s*out\s*,\s*0\s*,\s*a\[/.test(source)) return 'Each thread still adds its own number to <code>out[0]</code>. Let one thread of each warp add the total of its warp.';
      return '';
    },
    solution: [['    i = cuda.grid(1)\n    # Each warp should add\n    # up its 32 numbers\n    # with shuffles first.\n    # Then one thread of\n    # each warp adds the\n    # warp\'s total to\n    # out[0].\n    cuda.atomic.add(out, 0, a[i])', '    i = cuda.grid(1)\n    v = a[i]\n    step = 16\n    while step > 0:\n        v += cuda.shfl_down_sync(\n            ALL, v, step)\n        step //= 2\n    if cuda.threadIdx.x % 32 == 0:\n        cuda.atomic.add(out, 0, v)'], ['total[16, 16](a, out)', 'total[2, 128](a, out)']],
    pass: 'Full warps add up their numbers by passing values, and only 8 additions go to <code>out[0]</code>, where there were 256.',
  },
  done: 'This was the last page of the chapter “Read once and fill the warps”. You can let threads read a value once, fill their warps and pass values inside a warp.',
};
