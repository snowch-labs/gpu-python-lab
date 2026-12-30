// SPDX-License-Identifier: MIT
import {onceOrMonthly} from '../openings.mjs';
import {cachePicture} from '../cycles.mjs';

export default {
  id: 'the-same-start', title: 'The same start for both',
  objective: 'Compare two kernels in one program, and see what can make a comparison unfair.',
  topics: ['benchmark'],
  intro: `<p>Savings of 100 grow for a year. Two kernels work out the result:</p>
<ul>
<li><code>once</code> multiplies one time, by the growth of a whole year.</li>
<li><code>monthly</code> multiplies 12 times, one after the other, by the growth of a month.</li>
</ul>
${onceOrMonthly}
<p>Lines 22 and 23 start both kernels on the same numbers, one after the other. The blocks run on SMs, the groups of cores of the GPU. The model GPU on this page counts the cycles of each launch, the ticks of the GPU’s clock. The pictures show the first warp of each launch, 32 threads that run each instruction together.</p>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def once(m, rate, out):
    i = cuda.grid(1)
    out[i] = m[i] * rate

@cuda.jit
def monthly(m, rate, out):
    i = cuda.grid(1)
    v = m[i]
    for month in range(12):
        v = v * rate
    out[i] = v

month = np.float32(1.01)
year = np.float32(1.01 ** 12)
m = np.full(256, 100, np.float32)
m = cuda.to_device(m)
out = cuda.device_array_like(m)
once[1, 256](m, year, out)
monthly[1, 256](m, month, out)
print(out.copy_to_host()[0])
`, look: [[7, 7], [13, 15], [22, 23]],
  question: 'Which launch takes fewer cycles in this program?',
  choices: {A: 'once', B: 'monthly', C: 'both the same'}, right: 'B',
  why: {
    A: '<strong>Not quite: it is B.</strong> <code>once</code> has less to do. But it runs first, and its numbers come all the way from memory. They stay in a cache, near the SMs, and <code>monthly</code> finds them there.',
    B: '<strong>Yes, B.</strong> But the comparison is not fair. <code>once</code> runs first, and its numbers come all the way from memory. They stay in a cache, near the SMs, and <code>monthly</code> finds them there.',
    C: '<strong>Not quite: it is B.</strong> <code>once</code> runs first, and its numbers come all the way from memory. They stay in a cache, near the SMs, and <code>monthly</code> finds them there.',
    '': '<strong>The answer is B.</strong> But the comparison is not fair. <code>once</code> runs first, and its numbers come all the way from memory. They stay in a cache, near the SMs, and <code>monthly</code> finds them there.',
  },
  cycles: {
    cards: [
      {picture: 'share', launch: 0, title: 'once', say: 'The numbers come from the GPU’s memory.'},
      {picture: 'share', launch: 1, title: 'monthly', say: 'More waits for results, but the numbers come from a cache.'},
    ],
    shows: [/^8\d\d cycles$/, /^[67]\d\d cycles$/],
  },
  mapIntro: 'Watch where the numbers of <code>m</code> stand when each launch reads them. The blocks may also run on the other SM.',
  map: {cycles: ({has, way, say}) => cachePicture({name: 'm', has, way}, say)},
  places: [
    {from: 20, to: 20, has: ['memory'], say: 'The numbers of <code>m</code> are in the GPU’s memory. A cache is a small, fast store that keeps a copy of what was read last. No cache has them yet.'},
    {from: 22, to: 22, has: ['memory', 'L2', 0], way: [['memory', 'L2'], ['L2', 0]], say: '<code>once</code> reads them from memory, the longest way. A copy stays in the L2 cache, which all SMs share.'},
    {from: 23, to: 23, has: ['memory', 'L2', 1], way: [['L2', 1]], say: '<code>monthly</code> reads the same numbers from the L2 cache. That saves it over 200 cycles. Its 12 multiplications cost it only about 90.'},
  ],
  after: `<h3>Which version is better?</h3>
<p>Give each launch a fresh copy of the numbers. Then neither finds them in a cache. In this model GPU <code>once</code> takes about 830 cycles, and <code>monthly</code> takes about 910. So <code>once</code> is the better one after all.</p>
<p>A fair comparison changes one thing only: the kernel. Everything else must be the same for both, such as the numbers, the number of threads and what the caches hold.</p>
<p>On a real GPU you would also start each version many times. Other work on the GPU can disturb a single run.</p>
<p>A program that measures how long each version takes is called a <strong>benchmark</strong>.</p>
<h3>On your own machine (optional)</h3>
<p>On a real GPU, NVIDIA’s profiler Nsight Compute reports, for each kernel, its time and why its warps waited.</p>
<p><a href="https://docs.nvidia.com/nsight-compute/">NVIDIA’s documentation of Nsight Compute</a></p>
<p class="takeaway"><strong>Remember:</strong> give both versions the same start. The one that runs second may find its numbers in a cache.</p>`,
  tryIt: 'Put line 23 before line 22, so that <code>monthly</code> runs first. Which launch takes fewer cycles now?',
  fix: {
    goal: 'Two kernels work out three times a number. This program compares them, but <code>add</code> runs second and finds the numbers in a cache. Give <code>add</code> a fresh start: replace line 20 by a line that copies the numbers in <code>v</code> to the GPU again.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def triple(a, out):
    i = cuda.grid(1)
    out[i] = a[i] * 3

@cuda.jit
def add(a, out):
    i = cuda.grid(1)
    out[i] = a[i] + a[i] + a[i]

v = np.arange(256)
a = cuda.to_device(v)
out = cuda.device_array_like(a)
triple[1, 256](a, out)
print(out.copy_to_host()[:5])

# Copy the numbers again here.
add[1, 256](a, out)
print(out.copy_to_host()[:5])
`, wanted: '[ 0  3  6  9 12]\n[ 0  3  6  9 12]',
    hints: ['Output should show the same five numbers twice, once for each kernel. The launches and the print lines can stay as they are.', 'Line 15 copies the numbers for the first launch. The second launch needs a line like it.'],
    cycles: {
      cards: [{picture: 'share', launch: 0, kernel: true}, {picture: 'share', launch: 1, kernel: true}],
      judge(launches) {
        if (launches.length !== 2) return `The program starts ${launches.length} ${launches.length === 1 ? 'launch' : 'launches'}. Start each of the two kernels once.`;
        // Numbers from the cache come in about half the time. The places of out do not matter: a store waits for nothing.
        const [first, second] = launches.map(({warps}) => warps.reduce((sum, {memory}) => sum + memory, 0));
        return second < first * .75 ? 'The second launch still finds its numbers in the cache. It should read a copy that no launch has read before.' : '';
      },
    },
    solution: [['# Copy the numbers again here.', 'a = cuda.to_device(v)']],
    again: {find: /np\.arange\(256\)/, put: 'np.arange(256) + 1', wanted: '[ 3  6  9 12 15]\n[ 3  6  9 12 15]', words: 'Output shows the wanted text, but not from the numbers in <code>v</code>. The page put other numbers there, and Output was wrong.'},
    pass: 'Both launches now read their numbers from memory, and they take nearly the same number of cycles. The lead of <code>add</code> came only from the cache.',
  },
  done: 'You know how to give two versions the same start.',
};
