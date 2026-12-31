// SPDX-License-Identifier: MIT
import {keep, time, varyPicture} from '../timeline.mjs';

// Step 3 draws the totals of the learner's run, from model.vary: the fixed cost of a copy in µs, and the
// time of the whole run (src/map.mjs). The two times are those that Output printed.
const chart = (upto, say, {vary}) => varyPicture({...vary, values: vary.values.slice(0, upto)}, {label: say, unit: 'µs'});
const printed = (run, what) => new RegExp(`^${what}: (\\d+) µs$`, 'm').exec(run.output)?.[1];
export default {
  id: 'how-small', title: 'How small is small enough?',
  objective: 'Change one number of the model, and see how the time of many copies follows it.',
  topics: ['performance model'],
  intro: `<p>The fixed cost of a copy is different on every machine. One run with one number cannot tell you what to do on yours.</p>
<p>So the program sets the numbers of the model of a machine itself: a <strong>performance model</strong>, a few numbers that stand for a machine. Line 3 gives it the settings of the model, and line 11 sets the fixed cost of a copy to 0.</p>
<p>Lines 12 and 13 ask the model for the time of the whole run again, for the fixed costs 0, 5, 10, 15 and 20 µs. A chart below Output shows them.</p>`,
  program: `from numba import cuda
import numpy as np
from course import model

def us(a, b):
    b.synchronize()
    ms = cuda.event_elapsed_time(
        a, b)
    return round(ms * 1000)

model.copy_cost_us = 0
model.vary('copy_cost_us', 0, 20,
           steps=5)
a = cuda.event()
b = cuda.event()
parts = [np.ones(1024, np.float32)
         for k in range(100)]
a.record()
for p in parts:
    cuda.to_device(p)
b.record()
print(f'100 copies: {us(a, b)} µs')

whole = np.concatenate(parts)
a.record()
cuda.to_device(whole)
b.record()
print(f'one copy: {us(a, b)} µs')
`, look: [[11, 13], [18, 28]],
  question: 'A copy now has no fixed cost. What does Output show?',
  choices: {A: 'The same time for both parts', B: 'The 100 copies still take far longer', C: '0 µs for both parts'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> With no fixed cost, only the bytes count, and both parts copy the same 400 KB.',
    B: '<strong>Not quite: it is A.</strong> The 100 copies took longer only because each paid the fixed cost. Without it, the same bytes take the same time.',
    C: '<strong>Not quite: it is A.</strong> The bytes still take time on the link, as fast as the link carries them. Only the fixed cost is 0.',
    '': '<strong>The answer is A.</strong> With no fixed cost, only the bytes count, and both parts copy the same 400 KB.',
  },
  timeline: {
    cards: [{picture: 'vary', title: 'The whole run, for each fixed cost', unit: 'µs', say: 'The ring is the run with the fixed cost of line 11. Each step of 5 µs adds about 505 µs.'}],
    shows: ['5 values'],
  },
  mapIntro: 'Watch the chart fill, one fixed cost at a time. A dot is the time of the whole run in the model.',
  map: {live: true, timeline: ({upto, say}, run) => chart(upto, say, run)},
  places: [
    {from: 11, to: 13, upto: 1, say: 'The program sets the fixed cost to 0, and asks for the time again at five fixed costs. The first dot is this run.',
      ran: ({vary}) => `In your run it took ${time(vary.values[0].totalUs)}.`},
    {from: 18, to: 22, upto: 1, say: 'At 0 µs, the 100 copies take only the time of their bytes on the link, and the CPU’s own work on them.',
      ran: run => `In your run: ${printed(run, '100 copies')} µs.`},
    {from: 24, to: 28, upto: 1, say: 'One copy of the same bytes takes as long. With no fixed cost, only the bytes count.',
      ran: run => `In your run: ${printed(run, 'one copy')} µs.`},
    {from: 12, to: 13, upto: 5, say: 'Each 5 µs of fixed cost adds 101 times 5 µs, about 505 µs, to the run, because 101 copies pay it.',
      ran: ({vary}) => `In your run, at ${vary.values.at(-1).value} µs the run takes ${time(vary.values.at(-1).totalUs)}.`},
  ],
  after: `<h3>Where does the time go?</h3>
<p>The line climbs by 101 times the fixed cost, once for each copy. So the number of copies decides how much a fixed cost matters, however small it is.</p>
<p>With 100 copies a fixed cost of 0.3 µs already adds 30 µs, as much as all the bytes. With 10,000 copies it would add 3 ms.</p>
<p>Changing one number of the model and watching the time shows what decides it, on any machine with numbers like these.</p>
<h3>What removes it</h3>
<p>Count the copies before you look for a faster link or a smaller fixed cost. Fewer copies make every fixed cost matter less, on any machine: join small arrays, as the lesson before did.</p>
<h3>On your own machine (optional)</h3>
<p>On a computer with an NVIDIA GPU, time the 100 copies of the lesson before with arrays of 1, 4 and 16 KB. Divide by 100 the time that is left as the arrays get smaller. That is about the fixed cost of a copy on your machine, with making room in the GPU’s memory.</p>
<p class="takeaway"><strong>Remember:</strong> multiply the fixed cost by the number of copies. Even a small fixed cost decides the time when the copies are many.</p>`,
  tryIt: 'Make the parts larger, <code>np.ones(16384, np.float32)</code> on line 16, and run again. Does the line climb faster, slower or the same?',
  fix: {
    goal: 'The program copies a table of 64 rows to the GPU, one row at a time, and adds up all its numbers. Output should show <code>65536</code>. Make the run take less than 400 µs in the model.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def add(a, out):
    i = cuda.grid(1)
    if i < a.size:
        v = a[i]
        cuda.atomic.add(out, 0, v)

table = np.ones((64, 1024),
               np.int32)
d = cuda.device_array_like(table)
for r in range(64):
    d[r].copy_to_device(table[r])
out = cuda.to_device(
    np.zeros(1, np.int32))
add[256, 256](d.reshape(-1), out)
print(out.copy_to_host()[0])
`,
    wanted: '65536',
    hints: ['Each row pays the fixed cost of a copy. How many copies does the table need?', 'A GPU array can take the whole table in one copy, with <code>copy_to_device</code> of the whole array.'],
    solution: [['for r in range(64):\n    d[r].copy_to_device(table[r])', 'd.copy_to_device(\n    table)']],
    timeline: {cards: [{picture: 'rows'}], most: 400, refuse: keep({inBytes: {min: 262144}, kernel: {min: 1}}), hints: ['The run still pays the fixed cost of a copy for each row.', 'Copy the whole table into <code>d</code> at once, without the loop.']},
    again: {find: /np\.ones\(\(64, 1024\),/, put: 'np.full((64, 1024), 2,', wanted: '131072', words: 'Output shows 65536 for a table of ones, but not the sum of other tables. The page put 2 in every place, and Output was wrong.'},
    pass: 'One copy of the whole table pays the fixed cost once, and the run takes about 70 µs in the model instead of 700 µs.',
  },
  done: 'You can change a number of the model, and see how the time of the run follows it.',
};
