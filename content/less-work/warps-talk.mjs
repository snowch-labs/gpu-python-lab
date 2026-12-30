// SPDX-License-Identifier: MIT
import {firstRound} from '../openings.mjs';
const halves = [16, 8, 4, 2, 1];
export default {
  id: 'warps-talk', title: 'Threads of a warp pass values',
  objective: 'Add up the numbers of a warp by passing values between its threads, with no shared memory and no waiting.',
  topics: ['shuffle'],
  intro: `<p>Both kernels add up 32 numbers in one warp, in 5 rounds. In each round, a thread adds the value of the thread <code>step</code> places further on, and <code>step</code> halves: 16, 8, 4, 2, 1.</p>
${firstRound}
<ul>
<li><code>total_shared</code> passes the values through shared memory. Only the threads below <code>step</code> add, and the block waits after each round.</li>
<li><code>total_warp</code> calls <code>cuda.shfl_down_sync(ALL, v, step)</code>. It gives each thread the <code>v</code> of the thread <code>step</code> places further on, straight from that thread. <code>ALL</code> is the number <code>0xffffffff</code>: it says that all 32 threads of the warp take part.</li>
</ul>`,
  program: `from numba import cuda
import numpy as np

ALL = 0xffffffff

@cuda.jit
def total_shared(a, out):
    t = cuda.threadIdx.x
    s = cuda.shared.array(
        32, np.float32)
    s[t] = a[t]
    cuda.syncthreads()
    step = 16
    while step > 0:
        if t < step:
            s[t] += s[t + step]
        cuda.syncthreads()
        step //= 2
    if t == 0:
        out[0] = s[0]

@cuda.jit
def total_warp(a, out):
    t = cuda.threadIdx.x
    v = a[t]
    step = 16
    while step > 0:
        v += cuda.shfl_down_sync(
            ALL, v, step)
        step //= 2
    if t == 0:
        out[0] = v

a = np.ones(32, np.float32)
a = cuda.to_device(a)
zero = np.zeros(1, np.float32)
out = cuda.to_device(zero)
total_shared[1, 32](a, out)
total_warp[1, 32](a, out)
print(out.copy_to_host())
`, look: [[16, 16], [28, 29]],
  question: 'In the last round, <code>step</code> is 1. How many of the 32 threads wait on line 16 then, and how many on line 28?',
  choices: {A: '31 and 0', B: '0 and 0', C: '16 and 16'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> On line 16 only thread 0 is below <code>step</code>, so 31 threads wait. On line 28 every thread takes a value and adds it, so none waits.',
    B: '<strong>Not quite: it is A.</strong> On line 16 only the threads below <code>step</code> add. When <code>step</code> is 1, that is thread 0 alone, and 31 threads wait.',
    C: '<strong>Not quite: it is A.</strong> Half of the threads wait in the first round of <code>total_shared</code>, but fewer add in each round. In the last, only thread 0 adds. On line 28 every thread adds in every round.',
    '': '<strong>The answer is A.</strong> On line 16 only thread 0 is below <code>step</code>, so 31 threads wait. On line 28 every thread takes a value and adds it, so none waits.',
  },
  counts: {
    intro: 'Each row of 32 boxes is the warp on that line, as a mean over its steps. Filled: a thread at work. Open: a thread that waits.',
    cards: [
      {line: 16, picture: 'warps', title: 'Line 16, through shared memory', say: 'Fewer threads add in each round. Most of them wait.'},
      {line: 28, picture: 'warps', launch: 1, title: 'Line 28, from thread to thread', say: 'All 32 threads work in every round.'},
    ],
    columns: ['warpSteps'],
    shows: ['20 warp steps', '9 warp steps'],
  },
  mapIntro: 'Watch the warp in each round of both loops.',
  map: {warps: true},
  places: [
    ...halves.map((step, n) => ({from: 16, to: 16, lanes: [[step, 32 - step]], say: `Round ${n + 1}: <code>step</code> is ${step}. ${step === 1 ? 'Thread 0 adds the value 1 place further on.' : `Threads 0 to ${step - 1} each add the value ${step} places further on.`}${step < 32 ? ` The other ${32 - step} threads wait.` : ''}`, ...(n < 4 ? {more: true} : {})})),
    {from: 17, to: 17, lanes: [[32, 0]], say: 'After each round the block waits, so that the next round reads only values that are added.'},
    ...[16, 1].map((step, n) => ({from: 28, to: 29, lanes: [[32, 0]], ...(n ? {} : {more: true}), say: n ? 'In the last round, <code>step</code> is 1, and still every thread takes a value and adds it. The total is in thread 0.' : 'In <code>total_warp</code> every thread takes the value <code>step</code> places further on, at once, and adds it. No thread waits, and nothing goes through shared memory.'})),
  ],
  after: `<h3>Why does no thread wait on line 28?</h3>
<p>The threads of one warp run together, so they can pass values to each other directly. <code>cuda.shfl_down_sync</code> needs no shared memory and no <code>cuda.syncthreads()</code>.</p>
<p>The threads above <code>step</code> add values that nobody needs. That costs nothing, because their warp takes the step anyway.</p>
<p>Passing values inside a warp like this is called a <strong>shuffle</strong>. The letters <code>shfl</code> are short for it.</p>
<p class="takeaway"><strong>Remember:</strong> inside one warp, pass values with <code>cuda.shfl_down_sync</code>.</p>`,
  tryIt: 'Change line 26 to <code>step = 8</code>. Which numbers does thread 0 add up now, and what does Output show?',
  fix: {
    goal: 'This kernel finds the largest of 32 numbers through shared memory. Output is right, but in each round most threads wait. Let the threads pass their values with <code>cuda.shfl_down_sync</code>, and keep the larger one, with no shared memory and no barrier.',
    program: `from numba import cuda
import numpy as np

ALL = 0xffffffff

@cuda.jit
def largest(a, out):
    t = cuda.threadIdx.x
    s = cuda.shared.array(
        32, np.float32)
    s[t] = a[t]
    cuda.syncthreads()
    step = 16
    while step > 0:
        if t < step:
            w = s[t + step]
            s[t] = max(s[t], w)
        cuda.syncthreads()
        step //= 2
    if t == 0:
        out[0] = s[0]

a = np.zeros(32, np.float32)
a[13] = 9
a = cuda.to_device(a)
zero = np.zeros(1, np.float32)
out = cuda.to_device(zero)
largest[1, 32](a, out)
print(out.copy_to_host())
`, wanted: '[9.]',
    hints: ['Output should show [9.]. Does each thread start with its own number <code>a[t]</code>, and does thread 0 store what it holds at the end?', 'In each round, <code>w = cuda.shfl_down_sync(ALL, v, step)</code> gives the <code>v</code> of the thread <code>step</code> places further on. Then <code>v = max(v, w)</code> keeps the larger one.'],
    solution: [['    s = cuda.shared.array(\n        32, np.float32)\n    s[t] = a[t]\n    cuda.syncthreads()\n    step = 16\n    while step > 0:\n        if t < step:\n            w = s[t + step]\n            s[t] = max(s[t], w)\n        cuda.syncthreads()\n        step //= 2\n    if t == 0:\n        out[0] = s[0]', '    v = a[t]\n    step = 16\n    while step > 0:\n        w = cuda.shfl_down_sync(\n            ALL, v, step)\n        v = max(v, w)\n        step //= 2\n    if t == 0:\n        out[0] = v\n\n\n\n']],
    again: {find: /a\[13\] = 9/, put: 'a[20] = 4', wanted: '[4.]', words: 'Output shows the wanted text, but not from the numbers in <code>a</code>. The page put another number there, and Output was wrong.'},
    refuse(source) {
      if (!/cuda\.shfl_down_sync/.test(source)) return 'The kernel does not call <code>cuda.shfl_down_sync</code> yet. Let the threads pass their values with it.';
      if (/cuda\.shared\.array|cuda\.syncthreads/.test(source)) return 'The threads of one warp pass values straight to each other. Take out the shared array and the barriers.';
      return '';
    },
    pass: 'All 32 threads work in each round now, and nothing goes through shared memory.',
  },
  done: 'You can let the threads of a warp pass values to each other.',
};
