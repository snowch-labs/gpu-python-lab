// SPDX-License-Identifier: MIT
import {keep} from '../timeline.mjs';
const program = `from numba import cuda
import numpy as np

@cuda.jit
def double(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] *= 2

hours = [np.full(600, h, np.int32)
         for h in range(24)]
total = 0
for h in hours:
    d = cuda.to_device(h)
    double[3, 256](d)
    total += d.copy_to_host().sum()
print(total)
`;
export default {
  id: 'join-the-pieces', kind: 'task', title: 'Join the pieces',
  objective: 'Find where the time of a program goes, and make it faster in the model with fewer copies and launches.',
  intro: `<p>A sensor sends 600 readings each hour. The program doubles the readings of each hour on the GPU, and adds them all up on the CPU.</p>
<p>Each hour is an array of its own. Here every reading of hour h is h, so that the sum is easy to check.</p>`,
  program,
  fix: {
    goal: `<p>The program is right, but slow. Make it take less than 500 µs in the model:</p>
<ul>
<li>Look at the timeline below Output first. Where does the time go?</li>
<li>Keep the arrays of the hours as they are, and keep the kernel <code>double</code>.</li>
</ul>
<p>The last line of Output shows the sum of all doubled readings.</p>`,
    program, wanted: [331200], shows: '331200', lines: 1,
    timeline: {cards: [{picture: 'rows'}, {picture: 'waited'}], most: 500, refuse: keep({inBytes: {min: 57600}, kernel: {min: 1}}), hints: ['Each hour pays the fixed cost of two copies and a launch, 24 times.', 'Join the hours into one array, copy it once, start one launch with enough blocks for all readings, and copy it back once.']},
    again: {find: /np\.full\(600, h, np\.int32\)/, put: 'np.full(600, h + 1, np.int32)', wanted: [360000], words: 'Output shows the wanted number, but not from the readings. The page added 1 to every reading, and Output was wrong.'},
    explain(got) {
      if (got.length !== 1) return 'The page looks for one number in the last line of Output, the sum. Leave the last line as it is.';
      if (got[0] === 165600) return 'The sum is 165600, which is the sum of the readings, not doubled. Does every reading go through <code>double</code>?';
      if (got[0] < 331200) return `The sum is ${got[0]}, less than it should be. Do the launches have a thread for every one of the 14,400 readings?`;
      return `The sum is ${got[0]}. With 600 readings of h in each hour h, doubled, it is 331200.`;
    },
    solution: [['total = 0\nfor h in hours:\n    d = cuda.to_device(h)\n    double[3, 256](d)\n    total += d.copy_to_host().sum()', 'whole = np.concatenate(hours)\nd = cuda.to_device(whole)\ndouble[57, 256](d)\nout = d.copy_to_host()\ntotal = out.sum()']],
    pass: 'Two copies and one launch do the work of 48 copies and 24 launches. The run takes about 50 µs in the model instead of 970 µs.',
  },
  done: 'This was the last page of the chapter "Where does the time go?". You can find where the time of a program goes in the model, and remove copies that are not needed.',
};
