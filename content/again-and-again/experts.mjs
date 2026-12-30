// SPDX-License-Identifier: MIT
import {threadsPicture} from '../threads.mjs';
import {keptLines} from '../keep-and-reuse/kept-lines.mjs';
const mend = `from numba import cuda
import numpy as np

@cuda.jit
def tally(e, c):
    i = cuda.grid(1)
    cuda.atomic.add(c, e[i], 1)

experts = [2, 2, 0, 1, 2, 0, 3]
a = np.array(experts, np.int32)
e = cuda.to_device(a)
zero = np.zeros(4, np.int32)
d = cuda.to_device(zero)
tally[1, 7](e, d)
m = d.copy_to_host()
pos = np.zeros(4, np.int32)
for g in range(1, 4):
    pos[g] = pos[g - 1] + m[g]
print(m, pos)
`;
const others = keptLines(mend, ['    pos[g] = pos[g - 1] + m[g]']);
const E = [1, 0, 1, 2, 0, 1], all = [0, 1, 2, 3, 4, 5];
const map = {arrays: [{name: 'e', values: E}, {name: 'c', values: [0, 0, 0]}], threads: 6, group: 'one block'};
export default {
  id: 'experts', title: 'Send each word to its expert',
  objective: 'Count the words of each expert, and find where the group of each expert begins.',
  topics: ['mixture of experts'],
  intro: `<p>Some language models have several small parts, called <strong>experts</strong>, and each word goes to one of them. The work of each expert runs in a kernel. To start each expert once, and not once for each word, the words of one expert must stand together in a group. Here six words go to three experts, 0, 1 and 2.</p>
<ul>
<li>Line 7: thread i adds 1 to the count of the expert of word i, <code>c[e[i]]</code>. Two threads may add to the same count at the same time, so the line uses <code>cuda.atomic.add</code>.</li>
<li>Lines 16 to 18: <code>at[g]</code> is the place where the group of expert g begins. <code>range(1, 3)</code> counts 1 and 2.</li>
</ul>
<figure class="intro-picture">${threadsPicture(map, {}, 'The GPU’s memory holds the experts e of six words, 1, 0, 1, 2, 0 and 1, and three counts c, each 0. Below them are six threads of one block.')}
<figcaption>Thread i works for word i, which goes to expert <code>e[i]</code>.</figcaption></figure>`,
  program: `from numba import cuda
import numpy as np

@cuda.jit
def count(e, c):
    i = cuda.grid(1)
    cuda.atomic.add(c, e[i], 1)

experts = [1, 0, 1, 2, 0, 1]
a = np.array(experts, np.int32)
e = cuda.to_device(a)
zero = np.zeros(3, np.int32)
c = cuda.to_device(zero)
count[1, 6](e, c)
n = c.copy_to_host()
at = np.zeros(3, np.int32)
for g in range(1, 3):
    at[g] = at[g - 1] + n[g - 1]
print(n, at)
`, look: [[16, 18]],
  question: 'The groups stand one after the other: expert 0, then 1, then 2. What will Output show?',
  choices: {A: '[2 3 1] [0 2 5]', B: '[2 3 1] [2 5 6]', C: '[2 3 1] [0 1 2]'}, right: 'A',
  why: {
    A: '<strong>Yes, A.</strong> Expert 0 has 2 words, so its group fills places 0 and 1. The group of expert 1 begins at place 2, and fills 3 places. So the group of expert 2 begins at place 5.',
    B: '<strong>Not quite: it is A.</strong> These are the places where each group ends. The group of expert 0 begins at place 0. Each later group begins where the groups before it end: at 2, and at 2 + 3 = 5.',
    C: '<strong>Not quite: it is A.</strong> A group needs one place for each of its words, not one place in all. Expert 0 has 2 words, so the group of expert 1 begins at place 2, and that of expert 2 at 5.',
    '': '<strong>The answer is A.</strong> Expert 0 has 2 words, so its group fills places 0 and 1. The group of expert 1 begins at place 2, and fills 3 places. So the group of expert 2 begins at place 5.',
  },
  mapIntro: 'Watch the counts <code>c</code> on the GPU. The places where the groups begin are worked out on the CPU, and are not in the picture.',
  map,
  places: [
    {from: 6, to: 6, hold: all.map(String), say: 'Each thread gets its number <code>i</code>. Thread i works for word i.'},
    {from: 7, to: 7, hold: E.map(String), reads: all.map(i => [i, 'e', i]), stores: all.map(i => [i, 'c', E[i]]), arrays: {c: [2, 3, 1]}, say: 'Each thread reads the expert of its word, and adds 1 to the count of that expert. Three threads add to the count of expert 1, so it becomes 3.'},
    {from: 16, to: 18, arrays: {c: [2, 3, 1]}, say: 'The CPU works out where each group begins. Expert 0 begins at 0. Expert 1 begins after the 2 words of expert 0, and expert 2 after 2 + 3 words.'},
    {from: 19, to: 19, arrays: {c: [2, 3, 1]}, say: 'Output shows the counts, and the places where the groups begin.'},
  ],
  after: `<h3>Why the groups?</h3>
<p>With the counts and the places where the groups begin, each word can take its place in the group of its expert. Then each expert starts once, on all its words at the same time. Here that is 3 launches, one for each expert, and not 6.</p>
<p>The place where each group begins is a running total of the counts: each group begins where all groups before it end.</p>
<p>A model that sends each word to an expert is called a <strong>mixture of experts</strong>.</p>
<p class="takeaway"><strong>Remember:</strong> to start each expert once, count the words of each expert. The group of an expert begins at the total of the counts before it.</p>`,
  tryIt: 'Send every word to expert 0: <code>experts = [0, 0, 0, 0, 0, 0]</code>. Where do the groups begin now?',
  fix: {
    goal: 'Here seven words go to four experts. Output should show <code>m</code>, the count of each expert, and <code>pos</code>, the place where its group begins: <code>[2 1 3 1] [0 2 3 6]</code>. The places are wrong. Change one line.',
    program: mend, wanted: '[2 1 3 1] [0 2 3 6]',
    hints: ['The group of expert 1 comes right after the group of expert 0. How many places does the group of expert 0 fill?', 'Each group begins where the group before it ends: add the count of the expert before it, <code>m[g - 1]</code>.'],
    refuse: source => others(source) ? '' : 'Change only the line that works out <code>pos[g]</code>, and leave the other lines as they were.',
    solution: [['    pos[g] = pos[g - 1] + m[g]', '    pos[g] = pos[g - 1] + m[g - 1]']],
    again: {find: /experts = \[2, 2, 0, 1, 2, 0, 3\]/, put: 'experts = [0, 3, 3, 1, 0, 2, 3]', wanted: '[2 1 1 3] [0 2 3 4]', words: 'The output is right for these experts, but not for other ones. Let the program count the words and work out the places.'},
    pass: 'Each group now begins after the words of all experts before it, so no two groups share a place.',
  },
  done: 'You can count the words of each expert, and find where its group begins.',
};
