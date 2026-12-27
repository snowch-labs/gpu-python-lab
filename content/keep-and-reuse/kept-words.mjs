// SPDX-License-Identifier: MIT
const TEXT = [1, 0, 2, 1], OTHER = [2, 1, 0, 2];
// The mix that each new word gets, as the program prints it, also with the mistakes that `explain` names.
//   keep    'own': thread n keeps the key and value of word n; 'all': every thread stores the new word; 'none'
//   times   the value is this times the word
//   into    'n': each mix goes to out[n]; '0': all of them to out[0]
// NumPy rounds a half to the even number: 0.5 becomes 0.
const even = x => { const low = Math.floor(x), part = x - low; return part > .5 || (part === .5 && low % 2) ? low + 1 : low; };
const mix = (text, {keep = 'own', times = 10, into = 'n'} = {}) => {
  const k = text.map(() => 0), v = text.map(() => 0), out = text.map(() => 0);
  text.forEach((w, n) => {
    for (let j = 0; j <= n; j++) {
      if (keep === 'all' || (keep === 'own' && j === n)) { k[j] = w; v[j] = times * w; }
    }
    const e = k.slice(0, n + 1).map(key => Math.exp(w * key)), t = e.reduce((s, x) => s + x, 0);
    out[into === 'n' ? n : 0] += e.reduce((s, x, j) => s + x / t * v[j], 0);
  });
  return out.map(even);
};
// As NumPy prints whole floats: each number padded to the width of the widest.
const row = numbers => { const parts = numbers.map(n => `${n}.`), wide = Math.max(...parts.map(p => p.length)); return `[${parts.map(p => p.padStart(wide)).join(' ')}]`; };
const wanted = mix(TEXT), same = (a, b) => String(a) === String(b);
const program = `from numba import cuda
import numpy as np
import math

@cuda.jit
def step(w, n, kv, out):
    j = cuda.threadIdx.x
    t = cuda.shared.array(
        1, np.float32)
    if j == 0:
        t[0] = 0
    # 1. Thread n keeps the new
    # word: its key kv[0, n] and
    # its value kv[1, n].
    cuda.syncthreads()
    e = math.exp(w * kv[0, j])
    cuda.atomic.add(t, 0, e)
    cuda.syncthreads()
    # 2. Add the part of word j to
    # the mix of word n.

text = [${TEXT.join(', ')}]
z = np.zeros((2, 4), np.float32)
kv = cuda.to_device(z)
f = np.zeros(4, np.float32)
out = cuda.to_device(f)
for n in range(4):
    w = text[n]
    step[1, n + 1](w, n, kv, out)
print(out.copy_to_host().round(0))
`;
export default {
  id: 'kept-words', kind: 'task', title: 'Each new word reads the kept keys',
  objective: 'Keep the key and the value of each new word, and let the word mix the values of all words so far.',
  intro: '<p>Each word has a key and a <strong>value</strong>, the number that it passes on to each word that looks at it. The new word mixes the values of all words so far: each value times its probability, added up. A text of four words comes one word at a time. At step <code>n</code> the kernel gets only the new word <code>w</code>, and one thread for each word so far. The keys and values of the earlier words are not made again. They wait in the kept array <code>kv</code>. Row 0 holds the keys, and row 1 the values. Each step adds the numbers <code>e</code> of all its threads into one total, <code>t[0]</code>, in shared memory. The scores are small, so <code>math.exp</code> cannot give a number that is too large.</p>',
  program,
  fix: {
    goal: `<p>The kernel is not finished. Write the two missing parts, so that:</p>
<ul>
<li>one thread, such as thread <code>n</code>, keeps the new word in place <code>n</code>: its key <code>kv[0, n]</code> is <code>w</code>, and its value <code>kv[1, n]</code> is 10 × <code>w</code>. The kept words stay as they are</li>
<li>each thread adds the part of its word to <code>out[n]</code>: its probability, <code>e</code> divided by the total <code>t[0]</code>, times its value <code>kv[1, j]</code></li>
</ul>
<p>The score of word j is the new word times the key of word j. That part is written already. Output should show <code>${row(wanted)}</code>, the mixes rounded to whole numbers.</p>`,
    program, wanted, lines: 1, shows: row(wanted),
    // A store into kv that every thread makes does the work again in each thread.
    refuse: source => /^ {4}kv\s*\[/m.test(source.replace(/#.*$/gm, '')) ? 'Every thread stores the new word into <code>kv</code>, so the same work is done in each thread. Let one thread keep it, inside an <code>if</code>.' : '',
    again: {find: new RegExp(`text = \\[${TEXT.join(', ')}\\]`), put: `text = [${OTHER.join(', ')}]`, wanted: mix(OTHER), words: 'The mixes are right, but the program is wrong for another text. Let the kernel keep each new word, <code>w</code>, and mix the kept values.'},
    // Says what is still wrong, from the numbers that the program printed. A hint about one mistake
    // shows only when the whole output fits that mistake.
    explain(got) {
      if (got.length !== 4) return 'The page finds fewer than four mixes in Output. Where Output shows <code>nan</code>, a total was 0 or was read from the wrong place. Does part 2 divide by <code>t[0]</code>?';
      if (got.every(n => n === 0)) return 'Every mix is 0. Does thread <code>n</code> keep the value of the new word in <code>kv[1, n]</code>, and does part 2 add each part to <code>out[n]</code>?';
      if (same(got, mix(TEXT, {keep: 'all'}))) return 'Each word got only its own value, 10 times the word. Does part 2 multiply by the value of word j, <code>kv[1, j]</code>? And does only place <code>n</code> of <code>kv</code> change in each step?';
      if (same(got, mix(TEXT, {times: 1}))) return 'Each mix is about a tenth of what it should be. The value of a word is 10 times the word, and it stands in row 1. Does thread <code>n</code> keep <code>10 * w</code> in <code>kv[1, n]</code>, and does part 2 multiply by <code>kv[1, j]</code>?';
      if (got.every(n => n === 1)) return 'Each mix is 1, the total of the probabilities. Multiply each probability by the value of its word, <code>kv[1, j]</code>.';
      if (same(got, mix(TEXT, {into: '0'}))) return 'All four mixes went into <code>out[0]</code>. Add the part of each thread to the mix of the new word, <code>out[n]</code>.';
      return `Some mixes are not right yet. Output should show ${row(wanted)}.`;
    },
    solution: [['    # 1. Thread n keeps the new\n    # word: its key kv[0, n] and\n    # its value kv[1, n].\n', '    if j == n:\n        kv[0, n] = w\n        kv[1, n] = 10 * w\n'],
      ['    # 2. Add the part of word j to\n    # the mix of word n.\n', '    m = e / t[0] * kv[1, j]\n    cuda.atomic.add(out, n, m)\n']],
    pass: 'Each step kept one new key and one new value. The earlier words came from the kept array, so no key was made twice.',
  },
  done: 'This was the last page of this chapter. You can keep results that the next word needs again, fill the kept array from a prompt, and keep keys in one byte. You can also work out how many words fit in memory.',
};
