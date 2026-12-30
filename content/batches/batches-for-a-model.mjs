// SPDX-License-Identifier: MIT
import {keep} from '../timeline.mjs';

const program = `from numba import cuda
import numpy as np
from course import model

@cuda.jit
def square(a, out):
    i = cuda.grid(1)
    if i < a.size:
        v = a[i] * a[i]
        cuda.atomic.add(out, 0, v)

N = 5000
B = 250
x = np.arange(N, dtype=np.float32)
x = x % 7
d = cuda.device_array(
    B, np.float32)
out = cuda.to_device(
    np.zeros(1, np.float32))
n = (B + 255) // 256
for k in range(0, N, B):
    p = x[k:k + B]
    model.prepare(p)
    d.copy_to_device(p)
    square[n, 256](d, out)
print(int(out.copy_to_host()[0]))
`;
export default {
  id: 'batches-for-a-model', kind: 'task', title: 'Batches for a model',
  objective: 'Choose a batch size that makes a loop fast enough, and keep the result right when the last batch is short.',
  intro: `<p>A program feeds 5,000 samples to a kernel in batches of 250, and adds up their squares. The CPU gets each batch ready with <code>model.prepare</code>, as a data loader would.</p>
<p>Line 20 works out how many blocks of 256 threads a batch needs, so the launch fits any batch size.</p>`,
  program,
  fix: {
    goal: `<p>The program is right, but slow. Make it take less than 300 µs in the model:</p>
<ul>
<li>Keep at least 3 batches, the call to <code>model.prepare</code>, and all 5,000 samples.</li>
<li>Make the sum right for any number of samples, also when it is not a multiple of the batch size.</li>
</ul>
<p>The last line of Output shows the sum of the squares.</p>`,
    program, wanted: [64975], shows: '64975', lines: 1,
    timeline: {cards: [{picture: 'rows'}], most: 300, refuse: keep({kernel: {min: 3}, inBytes: {min: 20000}, cpuBytes: {min: 20000}}), hints: ['Which costs does each of the 20 batches pay, whatever its size?', 'Make the batches larger, for example 1,024 samples. Then 5,000 is not a multiple of the batch size, so check what the last batch copies and what the kernel reads.']},
    again: {find: /N = 5000/, put: 'N = 4321', wanted: [56148], words: 'Output is right for 5,000 samples, but not for 4,321. With 4,321 the last batch is short. Copy only its samples, and give the kernel only its places.'},
    explain(got) {
      if (got.length !== 1) return 'The page looks for one number in the last line of Output, the sum. Leave the last line as it is.';
      if (got[0] > 64975) return `The sum is ${got[0]}, more than the 64975 of the 5,000 squares. Does the kernel of the last batch read places of <code>d</code> that the batch did not fill?`;
      return `The sum is ${got[0]}. The squares of the 5,000 samples add up to 64975. Does every sample reach the kernel once?`;
    },
    solution: [['B = 250', 'B = 1024'], ['    d.copy_to_device(p)', '    d[:p.size].copy_to_device(p)'], ['    square[n, 256](d, out)', '    square[n, 256](d[:p.size], out)']],
    pass: 'With batches of 1,024, 5 batches pay the fixed costs in place of 20, and the partial batch of 904 adds only its own samples. The run takes 172 µs in the model in place of 621 µs.',
  },
  done: 'This was the last page of the chapter “Batches”. You can choose the size of a batch, handle a short last batch, and collate a batch before one copy.',
};
