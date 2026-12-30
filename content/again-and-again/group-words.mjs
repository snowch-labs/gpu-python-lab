// SPDX-License-Identifier: MIT
const EXPERTS = [1, 0, 1, 2, 0, 1], WORDS = [3, 8, 4, 7, 5, 9], OTHER = [6, 2, 9, 1, 8, 4];
// The words in the groups of their experts, expert 0 first, each group in the order of the text.
const grouped = words => [0, 1, 2].flatMap(x => words.filter((_, i) => EXPERTS[i] === x));
const wanted = grouped(WORDS), row = numbers => `[${numbers.join(' ')}]`, same = (a, b) => String(a) === String(b);
const program = `from numba import cuda
import numpy as np

@cuda.jit
def count(e, c):
    i = cuda.grid(1)
    cuda.atomic.add(c, e[i], 1)

@cuda.jit
def place(x, e, first, out):
    i = cuda.grid(1)
    # 1. Count r, the words before
    # word i that go to the same
    # expert as word i.
    #
    # 2. Store word i in its group,
    # in place first[e[i]] + r.

experts = [${EXPERTS.join(', ')}]
words = [${WORDS.join(', ')}]
a = np.array(experts, np.int32)
e = cuda.to_device(a)
b = np.array(words, np.int32)
x = cuda.to_device(b)
zero = np.zeros(3, np.int32)
c = cuda.to_device(zero)
count[1, 6](e, c)
n = c.copy_to_host()
at = np.zeros(3, np.int32)
for g in range(1, 3):
    at[g] = at[g - 1] + n[g - 1]
f = cuda.to_device(at)
z = np.zeros(6, np.int32)
out = cuda.to_device(z)
place[1, 6](x, e, f, out)
print(out.copy_to_host())
`;
export default {
  id: 'group-words', kind: 'task', title: 'Each word to its group',
  objective: 'Put each word in the group of its expert, without gaps and in the order of the text.',
  intro: '<p>Six words go to three experts. The program counts the words of each expert, and works out <code>first</code>, the place where the group of each expert begins. Now each word should take its place in the group of its expert, so that each expert can start once, on its whole group.</p>',
  program,
  fix: {
    goal: `<p>The kernel <code>place</code> is not finished. Write the two missing parts, so that thread <code>i</code>:</p>
<ul>
<li>counts in <code>r</code> the words before word i that go to the same expert: each word j before it, with <code>e[j] == e[i]</code></li>
<li>stores the word <code>x[i]</code> in <code>out</code>, in place <code>first[e[i]] + r</code></li>
</ul>
<p>Then the group of each expert keeps its words in the order of the text. Output should show <code>${row(wanted)}</code>: the group of expert 0, then 1, then 2.</p>`,
    program, wanted, lines: 1, shows: row(wanted),
    again: {find: new RegExp(`words = \\[${WORDS.join(', ')}\\]`), put: `words = [${OTHER.join(', ')}]`, wanted: grouped(OTHER), words: 'The groups are right for these words, but the program is wrong for other words. Let each thread store its own word, <code>x[i]</code>.'},
    // Says what is still wrong, from the numbers that the program printed. A hint about one mistake
    // shows only when the whole output fits that mistake.
    explain(got) {
      if (got.length !== 6) return `The page finds ${got.length} numbers in Output, and not six. Does the program print <code>out</code> as it is?`;
      if (got.every(n => n === 0)) return 'Every place of <code>out</code> is still 0. Does part 2 store the word <code>x[i]</code> in <code>out</code>?';
      if (same(got, grouped([0, 1, 2, 3, 4, 5]))) return 'Output shows the numbers of the words, 0 to 5, in the right places. Store the word itself, <code>x[i]</code>, and not its number <code>i</code>.';
      if (same(got, wanted.slice().reverse())) return 'The groups stand in the wrong order. Expert 0 comes first, and the group of expert g begins at <code>first[g]</code>.';
      // No word is 0, so a 0 in out is a place that no word reached.
      const empty = got.indexOf(0);
      if (empty >= 0 && got.every(v => v === 0 || WORDS.includes(v))) return `Place ${empty} of <code>out</code> is still 0, so some words share a place, or are not stored. Does each word go to <code>first[e[i]] + r</code>: the place where its group begins, plus <code>r</code>? And does <code>r</code> count only the words before word i that go to its expert?`;
      if (!same([...got].sort((m, n) => m - n), [...WORDS].sort((m, n) => m - n))) return 'Some words are missing from Output, or stand twice. Does each thread store its own word, <code>x[i]</code>? And does it count in <code>r</code> only the words before it that go to its own expert?';
      return `Each word is there once, but not in its place yet. Output should show ${row(wanted)}: the group of expert 0, then 1, then 2, each in the order of the text.`;
    },
    solution: [['    # 1. Count r, the words before\n    # word i that go to the same\n    # expert as word i.\n    #\n', '    r = 0\n    for j in range(i):\n        if e[j] == e[i]:\n            r += 1\n'],
      ['    # 2. Store word i in its group,\n    # in place first[e[i]] + r.\n', '    p = first[e[i]] + r\n    out[p] = x[i]\n']],
    pass: 'Each word counted the words before it in its own group, so the six words took six different places. Now each expert could start once, on its group.',
  },
  done: 'This was the last page of the chapter “Fewer kernel launches”. You can count the launches of each step, join small kernels, and group the words of each expert so that it starts once.',
};
