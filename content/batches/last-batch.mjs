// SPDX-License-Identifier: MIT
import {bufferPicture} from './pictures.mjs';

const VALUES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
export default {
  id: 'last-batch', title: 'The last batch is short',
  objective: 'Find old values that a short last batch leaves in a GPU array, and give the kernel only the places of its batch.',
  topics: ['partial batch'],
  intro: `<p>A program makes one GPU array for a batch, and copies each batch into it in turn. That saves making a new array for every batch.</p>
<p>Here 10 numbers go in batches of 4. So the last batch has only 2 numbers. Line 19 copies a batch into the first places of <code>d</code>, as many as it has.</p>
<p>The kernel adds every number it gets to <code>out</code>. The numbers are 1 to 10, so the total should be 55.</p>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def add(a, t):
    i = cuda.grid(1)
    if i < a.size:
        cuda.atomic.add(t, 0, a[i])

x = np.arange(1, 11,
              dtype=np.float32)
B = 4
d = cuda.device_array(
    B, np.float32)
out = cuda.to_device(
    np.zeros(1, np.float32))
for k in range(0, x.size, B):
    p = x[k:k + B]
    d[:p.size].copy_to_device(p)
    add[1, B](d, out)
print(out.copy_to_host())
`, look: [[17, 20]],
  question: 'Output shows [70.], but 1 + 2 + … + 10 is 55. Where do the other 15 come from?',
  choices: {A: 'The last batch adds 7 and 8 again, left in d by the batch before', B: 'Two threads add to out at the same time, and an add is lost', C: 'float32 rounds the sum'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> The last batch fills only places 0 and 1 of <code>d</code>. Places 2 and 3 still hold 7 and 8, and the kernel adds them too: 7 + 8 = 15.',
    B: '<strong>Not quite: it is A.</strong> <code>cuda.atomic.add</code> loses no add. And a lost add would make the total smaller, not larger.',
    C: '<strong>Not quite: it is A.</strong> float32 holds whole numbers this small exactly. The extra 15 are 7 and 8, added twice.',
    '': '<strong>The answer is A.</strong> The last batch fills only places 0 and 1 of <code>d</code>. Places 2 and 3 still hold 7 and 8, and the kernel adds them too.',
  },
  mapIntro: 'Watch the numbers of each batch arrive in d, and which places of d the kernel adds.',
  map: {timeline: ({batch, cut, say}) => bufferPicture(VALUES, 4, {batch, cut, label: say})},
  places: [
    {from: 19, to: 20, batch: 0, say: 'The first batch copies 1 to 4 into <code>d</code>, and the kernel adds all four places. The total is 10.'},
    {from: 19, to: 20, batch: 1, say: 'The second batch copies 5 to 8 over them. The total is now 36.'},
    {from: 18, to: 19, batch: 2, say: 'The last batch has only 2 numbers, 9 and 10. The copy fills places 0 and 1. Places 2 and 3 still hold 7 and 8 from the batch before.'},
    {from: 20, to: 20, batch: 2, say: 'The kernel gets all of <code>d</code>, so it adds 9, 10 and the old 7 and 8. The total is 70, not 55.'},
    {from: 20, to: 20, batch: 2, cut: true, say: 'Given <code>d[:p.size]</code>, the kernel gets only the 2 places of the last batch. Then the total is 55.'},
  ],
  after: `<h3>Why is the total wrong?</h3>
<p>A last batch with fewer samples than the others is a <strong>partial batch</strong>. It comes whenever the number of samples is not a multiple of the batch size.</p>
<p>The GPU array is as long as a whole batch, and a copy does not clear it. So the places that the partial batch does not fill keep the values of the batch before. A kernel that uses the whole array reads them as data.</p>
<p>No error shows it. The result is only wrong, and only when the samples do not divide into whole batches. A test with a size that divides can miss it.</p>
<p>The kernel needs the length of this batch. Give it a slice of the array, <code>d[:p.size]</code>, or pass the length as a number. Test with a number of samples that does not divide.</p>
<p class="takeaway"><strong>Remember:</strong> the last batch can be short. Give the kernel the length of each batch, not the length of the array.</p>`,
  tryIt: 'Make the batches 5 numbers long, <code>B = 5</code> on line 12. Is the total right now, and is the program?',
  fix: {
    goal: 'The program counts the numbers above 5, in batches of 4. Output should show <code>[5]</code>, but it shows <code>[6]</code>. Keep the batches of 4 and the GPU array <code>d</code>, and make the count right for any number of samples.',
    program: `from numba import cuda
import numpy as np

@cuda.jit
def count(a, out):
    i = cuda.grid(1)
    if i < a.size and a[i] > 5:
        cuda.atomic.add(out, 0, 1)

x = np.array([9, 2, 7, 1, 8,
              3, 6, 4, 2, 7],
             np.int32)
B = 4
d = cuda.device_array(
    B, np.int32)
out = cuda.to_device(
    np.zeros(1, np.int32))
for k in range(0, x.size, B):
    p = x[k:k + B]
    d[:p.size].copy_to_device(p)
    count[1, B](d, out)
print(out.copy_to_host())
`,
    wanted: '[5]',
    hints: ['Which numbers does <code>d</code> hold in its places 2 and 3 when the last batch comes?', 'The kernel counts in every place of the array it gets. Give it a slice of <code>d</code> as long as this batch.'],
    solution: [['    count[1, B](d, out)', '    count[1, B](d[:p.size], out)']],
    refuse: source => /^B\s*=\s*4\b(?!\s*[*+<.])/m.test(source.replace(/#.*$/gm, '')) ? '' : 'Output is right, but the goal keeps batches of 4. With other batches the last one may be whole, and the mistake only hides. Put <code>B = 4</code> back, and give the kernel the places of its batch.',
    again: {find: /\[9, 2, 7/, put: '[1, 2, 7', wanted: '[4]', words: 'Output shows the wanted count for these numbers, but not for others. The page put 1 in place of the first 9, and Output was wrong.'},
    pass: 'The kernel now gets only the places of each batch. In the partial batch that is 2 places, and the old values in <code>d</code> are left alone.',
  },
  done: 'You can find a partial batch that reads old values, and give a kernel the length of each batch.',
};
