// SPDX-License-Identifier: MIT
const Q = [[1, 0], [0, 1], [1, 1], [1, 2]], K = [[1, 0], [0, 1], [1, 1], [0, 0]];
const VALS = [10, 20, 30, 40], OTHER = [40, 10, 30, 20];
// The mix that each word gets, as the program prints it, also with the mistakes that `explain` names.
const mix = (vals, {all = false, scores = true, values = true, swap = false} = {}) => Q.map((_, w) => {
  const e = K.map((_, j) => {
    if (!all && j > w) return 0;
    const [a, b] = swap ? [Q[j], K[w]] : [Q[w], K[j]];
    return Math.exp(scores ? a[0] * b[0] + a[1] * b[1] : 0);
  });
  const t = e.reduce((s, x) => s + x, 0);
  return Math.round(e.reduce((s, x, j) => s + x / t * (values ? vals[j] : 1), 0));
});
const wanted = mix(VALS), row = numbers => `[${numbers.map(n => `${n}.`).join(' ')}]`, same = (a, b) => String(a) === String(b);
const program = `import math
from numba import cuda
import numpy as np

@cuda.jit
def look(q, k, v, out):
    w = cuda.blockIdx.x
    j = cuda.threadIdx.x
    t = cuda.shared.array(
        1, np.float32)
    if j == 0:
        t[0] = 0
    cuda.syncthreads()
    e = np.float32(0)
    # 1. If word j is not after
    # word w, set e to math.exp
    # of the score of word j for
    # word w.
    cuda.atomic.add(t, 0, e)
    cuda.syncthreads()
    # 2. Add the part of word j to
    # the mix of word w.

queries = [[1, 0], [0, 1],
           [1, 1], [1, 2]]
keys = [[1, 0], [0, 1],
        [1, 1], [0, 0]]
vals = [${VALS.join(', ')}]
q = np.array(queries, np.float32)
k = np.array(keys, np.float32)
v = np.array(vals, np.float32)
q = cuda.to_device(q)
k = cuda.to_device(k)
v = cuda.to_device(v)
four = np.zeros(4, np.float32)
out = cuda.to_device(four)
look[4, 4](q, k, v, out)
print(out.copy_to_host().round(0))
`;
export default {
  id: 'words-before', kind: 'task', title: 'Every word looks at the words before it',
  objective: 'Let each of four words look at itself and the words before it, one block for each word.',
  topics: ['causal mask'],
  intro: '<p>A language model writes a text from the start, so a word may only look at itself and the words before it. Here four words each have a query, a key and a value. Block <code>w</code> works for word w, and in it thread <code>j</code> works for word j. The scores are small, so <code>math.exp</code> cannot give a number that is too large.</p>',
  program,
  fix: {
    goal: `<p>The kernel is not finished. Write the two missing parts, so that:</p>
<ul>
<li>for each word j that is not after word w, <code>e</code> becomes <code>math.exp</code> of its score</li>
<li>the score is the query of word w, <code>q[w]</code>, and the key of word j, <code>k[j]</code>, multiplied number by number and added</li>
<li>each thread adds its part to <code>out[w]</code>: its probability, <code>e</code> divided by the total <code>t[0]</code>, times its value <code>v[j]</code></li>
</ul>
<p>Output should show <code>${row(wanted)}</code>, the mixes rounded to whole numbers. The other lines are right already.</p>`,
    program, wanted, lines: 1, shows: row(wanted),
    again: {find: new RegExp(`vals = \\[${VALS.join(', ')}\\]`), put: `vals = [${OTHER.join(', ')}]`, wanted: mix(OTHER), words: 'The mixes are right, but the program is wrong for other values. Let each thread pass on a part of the value of its word, <code>v[j]</code>.'},
    // Says what is still wrong, from the numbers that the program printed. A hint about one mistake
    // shows only when the whole output fits that mistake.
    explain(got) {
      if (got.length !== 4) return 'The page finds fewer than four mixes in Output. Where Output shows <code>nan</code>, a total was 0 or was read from the wrong place. Does each word look at itself, and does part 2 divide by <code>t[0]</code>?';
      if (got.every(n => n === 0)) return 'Every mix is 0. Does part 2 add each thread’s part to <code>out[w]</code>?';
      if (same(got, mix(VALS, {all: true}))) return 'Each word looked at all four words. A word may only look at itself and the words before it, so word j counts only when j is not larger than w.';
      if (same(got, mix(VALS, {values: false}))) return 'Each mix is 1, the total of the probabilities. Multiply each probability by the value of its word, <code>v[j]</code>.';
      if (same(got, mix(VALS, {scores: false}))) return 'Each word got the plain mean of the values that it looked at, as if every word had the same score. Does part 1 take <code>math.exp</code> of the score, made from <code>q[w]</code> and <code>k[j]</code>?';
      if (same(got, [0, 0, 0, 1])) return 'Only one part arrived in each mix. When several threads change <code>out[w]</code> at the same time, some changes get lost: add with <code>cuda.atomic.add</code>.';
      if (same(got, VALS)) return 'Each word got only its own value. A word mixes the values of itself and all words before it, each value <code>v[j]</code> times its probability.';
      if (same(got, mix(VALS, {swap: true}))) return 'Each word looked at the right words, but the scores are not right. Does part 1 multiply <code>q[w, 0]</code> by <code>k[j, 0]</code>, and <code>q[w, 1]</code> by <code>k[j, 1]</code>?';
      return `Some mixes are not right yet. Output should show ${row(wanted)}.`;
    },
    solution: [['    # 1. If word j is not after\n    # word w, set e to math.exp\n    # of the score of word j for\n    # word w.\n', '    if j <= w:\n        a = q[w, 0] * k[j, 0]\n        b = q[w, 1] * k[j, 1]\n        e = math.exp(a + b)\n'],
      ['    # 2. Add the part of word j to\n    # the mix of word w.\n', '    m = e / t[0] * v[j]\n    cuda.atomic.add(out, w, m)\n']],
    pass: 'Each block gave its word a mix of the values of the words up to it. A later word added 0, because its <code>e</code> stayed 0, so it took no part of the total. The rule that leaves out the later words is called a <strong>causal mask</strong>.',
  },
  done: 'This was the last page of the chapter “Attention”. You can turn scores into probabilities, keep softmax from numbers that are too large, and let words look at each other as attention does.',
};
