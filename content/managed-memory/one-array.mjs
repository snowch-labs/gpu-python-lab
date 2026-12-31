// SPDX-License-Identifier: MIT
import {time, timelinePicture} from '../timeline.mjs';
import {RUNS} from './runs.mjs';
import {unwaited} from './waits.mjs';

const run = RUNS.one_array, copies = RUNS.one_array_copies;
const HEAD = `from numba import cuda
import numpy as np

@cuda.jit
def work(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] = a[i] * 2 + 1

`;
export default {
  id: 'one-array', title: 'One array for both',
  objective: 'Use one managed array on the CPU and the GPU, with no copy in the program, and see its pages move.',
  topics: ['managed memory'],
  intro: `<p>In the chapters before, an array reached the GPU only in a copy that the program asked for. Here the CPU and the GPU use one array.</p>
<p>Lines 11 and 12 make it with <code>cuda.managed_array</code>, 256 KB of numbers. Line 13 fills it on the CPU, line 14 runs the kernel on it, and line 15 makes the CPU wait for the GPU.</p>
<p>The program has no copy at all. Output shows <code>[3. 3. 3.]</code>, the numbers that the kernel wrote.</p>`,
  program: HEAD + `n = 1 << 16
m = cuda.managed_array(
    n, np.float32)
m[:] = 1
work[256, 256](m)
cuda.synchronize()
print(m[:3])
`, look: [[11, 16]],
  question: 'The program makes no copy. Does any byte of the array cross the link between the CPU and the GPU?',
  choices: {A: 'No, the CPU and the GPU use the same memory', B: 'Yes, the array crosses to the GPU before the kernel, and back after the wait', C: 'Yes, but only the 3 numbers that the print shows'}, right: 'B',
  why: {
    B: '<strong>Yes, B.</strong> The runtime moves the array for the program, in pieces of 64 KB. It crosses to the GPU before the kernel, and back after the wait.',
    A: '<strong>Not quite: it is B.</strong> Here the CPU and the GPU each have a memory of their own. The runtime moves the array between them for the program.',
    C: '<strong>Not quite: it is B.</strong> The array moves in pieces of 64 KB, not one number at a time. In the model all 4 pieces cross, both ways.',
    '': '<strong>The answer is B.</strong> The runtime moves the array for the program, in pieces of 64 KB. It crosses to the GPU before the kernel, and back after the wait.',
  },
  timeline: {
    cards: [{picture: 'rows', title: 'The timeline', say: 'The open bars are the pages of the array that move: to the GPU before the kernel, and back after the wait.'}],
    shows: [`${time(run.total)} in the model`],
  },
  mapIntro: 'Watch the array move on the timeline of the model, though the program has no copy.',
  map: {timeline: ({until, data = run, say}) => timelinePicture(data.rows, {total: run.total, until, label: say})},
  places: [
    {from: 13, to: 13, until: 0, say: 'The CPU writes 1 in every place of the array. Its 4 pieces of 64 KB are in the CPU’s memory now.'},
    {from: 14, to: 14, until: run.rows.sm[0][1], say: `Before the kernel starts, the model moves the 4 pieces to the GPU. That takes ${time(run.rows.in[0][1])}. Then the kernel runs for 20 µs.`},
    {from: 15, to: 16, until: run.total, say: `The CPU waits for the GPU. The kernel changed every piece, so all 4 move back to the CPU. The run takes ${time(run.total)} in the model.`},
    {from: 10, to: 16, until: run.total, data: copies, say: `The same work with an ordinary array, one copy to the GPU and one back, on the same scale. It takes ${time(copies.total)}. The next lesson shows where the difference comes from.`},
  ],
  after: `<h3>Where does the time go?</h3>
<p><strong>Managed memory</strong> is memory that the CPU and the GPU both use, through one array. The program makes no copy, but the bytes still cross the link. The runtime moves them for the program, in pieces called pages.</p>
<p>In this model a page is 64 KB. Before a kernel, the pages of its arrays that are in the CPU’s memory move to the GPU. Pages that the CPU never wrote, still all zeros, do not move. After the CPU waits, the pages that a kernel changed move back.</p>
<p>The model cannot see the CPU read a page. So it moves back every page that a kernel changed, even one that the CPU never reads. A real GPU moves a page when the CPU or a kernel first touches it, not when this model says.</p>
<h3>What removes it</h3>
<p>Nothing here: the program is shorter, and right. The pages cross either way, and the next lesson counts what each costs in the model.</p>
<p>One thing is still up to the program. The CPU must wait for the GPU before it uses a managed array that a kernel may still use. The runtime does not find a missing wait of this kind, and Output would look right. On a real GPU the CPU could read old values.</p>
<h3>On your own machine (optional)</h3>
<p>Nsight Systems can show the moves of managed memory on its timeline, in rows of their own. NVIDIA’s CUDA programming guide explains managed memory in its part on unified memory.</p>
<p><a href="https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#unified-memory-programming">NVIDIA’s CUDA programming guide on unified memory</a></p>
<p class="takeaway"><strong>Remember:</strong> managed memory saves the copies in the program, not the bytes on the link. Let the CPU wait for the GPU before it uses the array.</p>`,
  tryIt: 'Make the array twice as large, <code>n = 1 &lt;&lt; 17</code> on line 10, and 512 blocks on line 14. How many pages move now, and how long does the run take?',
  fix: {
    goal: 'The program copies <code>h</code> to the GPU and back. Make <code>h</code> a managed array instead, and let the kernel use it with no copy. Output should still show <code>[5. 5. 5.]</code>.',
    program: HEAD + `n = 1 << 15
h = np.zeros(
    n, np.float32)
h[:] = 2
d = cuda.to_device(h)
work[128, 256](d)
d.copy_to_host(h)
print(h[:3])
`,
    wanted: '[5. 5. 5.]',
    hints: ['Does the kernel get <code>h</code> itself, filled with 2?', 'Pass <code>h</code> to the kernel, and let the CPU wait for the GPU before the print.'],
    refuse(source) {
      if (!/cuda\.managed_array\(/.test(source)) return '<code>h</code> is still an ordinary NumPy array, copied to the GPU and back. Which call makes an array that the CPU and the GPU both use? Manuals has it, in the group “Move data between CPU and GPU”.';
      if (/cuda\.to_device\(|\.copy_to_host\(|\.copy_to_device\(/.test(source)) return 'The program still has a copy. A managed array needs none: pass it to the kernel as it is.';
      return unwaited(source);
    },
    solution: [['h = np.zeros(', 'h = cuda.managed_array('], ['d = cuda.to_device(h)\nwork[128, 256](d)\nd.copy_to_host(h)', 'work[128, 256](h)\ncuda.synchronize()\n']],
    timeline: {cards: [{picture: 'rows'}]},
    again: {find: /h\[:\] = 2/, put: 'h[:] = 4', wanted: '[9. 9. 9.]', words: 'Output shows the wanted numbers for an array of 2s, but not for others. The page put 4 in every place, and Output was wrong.'},
    pass: 'The program has no copy now, and the kernel works on <code>h</code> itself. In the model it takes 108 µs, against 61 µs with the two copies. The next lesson shows why.',
  },
  done: 'You can make a managed array, use it on the CPU and the GPU with no copy, and wait before the CPU reads it.',
};
