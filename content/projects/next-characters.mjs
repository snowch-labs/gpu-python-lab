// SPDX-License-Identifier: MIT
// The project of part 5. A tiny model of characters, made for this course from one sentence:
// it counts which character follows which, and writes a new text from those counts.
// Each step begins with the program that passed the step before.

const CHARS = ' aehnostu';
const TEXT = 'the hen sat on the nest as the sun set at ten ', OTHER_TEXT = 'the hen sat on the nest as ten hens sat at the hut ';
const RS = [0.76, 0.17, 0.27, 0.5, 0.91, 0.37, 0.07, 0.59, 0.24, 0.63, 0.06, 0.4, 0.43];
const OTHER_RS = [0.12, 0.88, 0.45, 0.93, 0.3, ...RS.slice(5)];

// What the program should print, worked out here as the kernels do it.
export const counts = text => {
  const x = [...text].map(ch => CHARS.indexOf(ch)), c = Array(81).fill(0);
  for (let i = 0; i + 1 < x.length; i++) c[x[i] * 9 + x[i + 1]]++;
  return c;
};
export const probabilities = c => c.map((n, at) => {
  let t = 0;
  for (let j = 0; j < 9; j++) t += c[at - at % 9 + j];
  return n / t;
});
// np.round rounds a half to the even number.
const even = v => Math.abs(v % 1) === 0.5 ? 2 * Math.round(v / 2) : Math.round(v);
export const percents = p => p.map(v => even(v * 100));
// `fixed`: every character is chosen from the row of t, as when k never changes.
export function choose(p, rs, {fixed = false} = {}) {
  let k = CHARS.indexOf('t');
  const ks = [k];
  for (const r of rs) {
    let s = 0, m = 0;
    const row = fixed ? CHARS.indexOf('t') : k;
    for (let j = 0; j < 8; j++) {
      s += p[row * 9 + j];
      if (s <= r) m = j + 1;
    }
    k = m;
    ks.push(k);
  }
  return ks;
}
const C = counts(TEXT), P = probabilities(C), KS = choose(P, RS);
const textOf = ks => ks.map(k => CHARS[k] ?? '?').join('');
const same = (a, b) => a.length === b.length && a.every((n, i) => n === b[i]);
const sum = values => values.reduce((a, b) => a + b, 0);
const transposed = values => values.map((_, at) => values[(at % 9) * 9 + Math.floor(at / 9)]);

// The programs. Each step adds to the answer of the step before.
const HEAD = 'from numba import cuda\nimport numpy as np\n\n';
const PAIRS_GIVEN = `@cuda.jit
def pairs(x, c):
    i = cuda.grid(1)
    # Add 1 to the count of the
    # characters i and i + 1.

`;
const PAIRS = `@cuda.jit
def pairs(x, c):
    i = cuda.grid(1)
    a = x[i]
    b = x[i + 1]
    at = a * 9 + b
    cuda.atomic.add(c, at, 1)

`;
const PROBS = `@cuda.jit
def probs(c, p):
    r = cuda.grid(1)
    row = r * 9
    t = 0
    for j in range(9):
        t += c[row + j]
    for j in range(9):
        p[row + j] = c[row + j] / t

`;
const PICK = `@cuda.jit
def pick(p, r, n, ks):
    k = ks[n]
    s = 0.0
    m = 0
    for j in range(8):
        s += p[k * 9 + j]
        if s <= r:
            m = j + 1
    ks[n + 1] = m

`;
const PICK_BYTES = `@cuda.jit
def pick(b, r, n, ks):
    k = ks[n]
    t = 0
    for j in range(9):
        t += b[k * 9 + j]
    s = 0.0
    m = 0
    for j in range(8):
        s += b[k * 9 + j] / t
        if s <= r:
            m = j + 1
    ks[n + 1] = m

`;
const SENTENCE = `text = "the hen sat on the nest "
text += "as the sun set at ten "
chars = " aehnostu"
n = len(text)
w = np.zeros(n, np.int64)
for i in range(n):
    w[i] = chars.index(text[i])
x = cuda.to_device(w)
z = np.zeros(81, np.int64)
c = cuda.to_device(z)
pairs[1, n - 1](x, c)
h = c.copy_to_host()
`;
const SHOW_COUNTS = 'print(h.reshape(9, 9))\n';
const MAKE_P = `f = np.zeros(81)
p = cuda.to_device(f)
probs[1, 9](c, p)
`;
const SHOW_P = `q = p.copy_to_host()
pc = np.round(q * 100)
print(pc.reshape(9, 9))
`;
const RANDOM = `rs = [0.76, 0.17, 0.27, 0.5, 0.91,
      0.37, 0.07, 0.59, 0.24, 0.63,
      0.06, 0.4, 0.43]
`;
const ON_CPU = `k = chars.index("t")
ks = [k]
for r in rs:
    s = 0.0
    m = 0
    for j in range(8):
        s += q[k * 9 + j]
        if s <= r:
            m = j + 1
    k = m
    ks.append(k)
out = ""
for k in ks:
    out += chars[k]
print(out)
print(ks)
`;
const ON_GPU = table => `g = np.zeros(14, np.int64)
g[0] = chars.index("t")
ks = cuda.to_device(g)
for n in range(13):
    pick[1, 1](${table}, rs[n], n, ks)
got = ks.copy_to_host()
out = ""
for k in got:
    out += chars[k]
print(out)
print(got)
`;
const BYTES = `b = np.array(h, np.int8)
c8 = cuda.to_device(b)
`;
const GIVEN = HEAD + PAIRS_GIVEN + RANDOM + SENTENCE + SHOW_COUNTS;
const COUNTED = HEAD + PAIRS + RANDOM + SENTENCE + SHOW_COUNTS;
const PROBABLE = HEAD + PAIRS + PROBS + RANDOM + SENTENCE + MAKE_P + SHOW_P;
const CHOSEN = HEAD + PAIRS + PROBS + RANDOM + SENTENCE + MAKE_P + SHOW_P + ON_CPU;
const ON_THE_GPU = HEAD + PAIRS + PROBS + PICK + RANDOM + SENTENCE + MAKE_P + ON_GPU('p');
const IN_BYTES = HEAD + PAIRS + PICK_BYTES + RANDOM + SENTENCE + BYTES + ON_GPU('c8');

// What Output should show, as NumPy prints it.
const grid = (values, cell) => {
  const width = Math.max(...values.map(v => cell(v).length));
  const rows = Array.from({length: 9}, (_, r) => `[${values.slice(9 * r, 9 * r + 9).map(v => cell(v).padStart(width)).join(' ')}]`);
  return `[${rows.join('\n ')}]`;
};
const SHOWS_COUNTS = grid(C, String), SHOWS_P = grid(percents(P), v => `${v}.`);

const sentence = {find: /text \+= "as the sun set at ten "\n/, put: `text += "${OTHER_TEXT.slice(24)}"\n`};
const random = {find: /rs = \[0\.76, 0\.17, 0\.27, 0\.5, 0\.91,/, put: `rs = [${OTHER_RS.slice(0, 5).join(', ')},`, wanted: choose(P, OTHER_RS),
  words: 'The text is right for these random numbers, but not for others. Let the program choose from the numbers in <code>rs</code>.'};

const quote = ks => `“${textOf(ks)}”`;
// The hints of steps 3 to 5. `none` says what to look at when every character after the t is a space,
// and `look` what to look at for any other text.
const RUNNING = 'For each <code>r</code>, do the running total and <code>m</code> start again from 0? Does the running total add the probabilities of row <code>k</code> in order? And does <code>m</code> become <code>j + 1</code> each time the running total is at most <code>r</code>?';
const chosen = (none, look = RUNNING) => got => {
  if (got.length !== KS.length) return `The last line of Output should be the list of ${KS.length} numbers: the t where the text begins, and the 13 characters chosen.`;
  if (same(got, KS)) return '';
  if (got[0] !== KS[0]) return `The list begins with ${got[0]}. It should begin with ${KS[0]}, the place of t in <code>chars</code>, where the text begins. Does the t stay in place 0, and does each choice go into the place after the character before it?`;
  if (got.slice(1).every(k => k === 0)) return `After the t every character is 0, a space. ${none}`;
  if (got.every(k => k === KS[0])) return 'Every character is t. Does each step start from the character chosen in the step before, and does that choice go into <code>ks</code>?';
  if (same(got, choose(P, RS, {fixed: true}))) return `The numbers give the text ${quote(got)}: every character was chosen from the row of t. After each choice, the next one should come from the row of the character just chosen.`;
  return `The numbers give the text ${quote(got)}, and they should give ${quote(KS)}. ${look}`;
};
// The launch in the loop: its arguments, and every way the program sets a name. A name may be set
// more than once, for example ks in step 3 and again in step 4, so any of them counts.
const launchIn = source => /^ {4}\w+\s*\[[^\]\n]*\]\s*\(([^)\n]*)\)/m.exec(source)?.[1].split(',').map(arg => arg.trim()) ?? [];
const setsOf = (source, name) => /^\w+$/.test(name) ? [...source.matchAll(new RegExp(`^${name}\\s*=\\s*(.*)$`, 'gm'))].map(([, value]) => value) : null;
const onDevice = (source, name) => { const sets = setsOf(source, name); return !sets || sets.some(value => /^cuda\.(to_device|device_array)/.test(value)); };
// The table and ks that the kernel reads should be arrays on the GPU. An argument that is not a plain name is not looked at.
const ON_DEVICE = source => {
  const [table, , , ks] = launchIn(source);
  if (table && !onDevice(source, table)) return `The kernel reads <code>${table}</code>, which is not on the GPU. Let it read the table on the GPU, made with <code>cuda.to_device</code>.`;
  if (ks && !onDevice(source, ks)) return 'Keep <code>ks</code> on the GPU: make it with <code>cuda.to_device</code>, and copy it back once, after the loop.';
  return '';
};
// In step 5 the table on the GPU is made from bytes: np.int8 in the line itself, or in a line of the array that it copies.
const BYTE = /np\.u?int8\b/;
const inBytes = (source, name) => {
  const sets = setsOf(source, name);
  if (!sets) return true;
  return sets.some(value => BYTE.test(value) || (/^cuda\.to_device\(\s*(\w+)\s*\)/.exec(value) && (setsOf(source, /^cuda\.to_device\(\s*(\w+)/.exec(value)[1]) ?? []).some(host => BYTE.test(host))));
};
const LAUNCH_IN_LOOP = source => /^ {4}\w+\[[^\]\n]+\]\(/m.test(source) ? '' : 'Let a kernel choose each character: launch it once in each step of the loop.';
const COPY_ONCE = source => /^ +.*copy_to_host/m.test(source) ? 'Copy the characters to the CPU once, after the loop, and not in each step.' : '';

export default {
  id: 'next-characters',
  part: 4,
  pictures: false,
  title: 'The next characters',
  objective: 'Make a tiny model that writes a new text, one character at a time, with its table on the GPU.',
  intro: `<p>A language model writes a text one piece at a time. For each step it gives every possible next piece a probability, and then it chooses one. In this project the pieces are characters, and the model is tiny. It learns from one sentence, “${TEXT.trim()}”, which character follows which.</p>
<p>The sentence uses 9 characters: a space and the letters a, e, h, n, o, s, t and u. So the model is a table of 9 × 9 = 81 counts, one for each pair of characters. In the last step it takes 81 bytes. The sentence and the table were made for this course, under the course’s licence.</p>
<p>The project is optional. It uses what part 5 showed: probabilities, results kept in the GPU’s memory, one launch for each new word, and numbers in one byte. Each step begins with your program from the step before.</p>`,
  finished: {
    text: `Your finished program counts the pairs of the sentence on the GPU, and keeps them in 81 bytes. Then it writes a new text, ${quote(KS)}, with one launch for each character.`,
  },
  steps: [{
    id: 'count-pairs',
    title: 'Count the pairs',
    goal: '<p>The program turns the text into numbers: <code>x[i]</code> is the place of character i in <code>chars</code>. So a space is 0, a is 1, and t is 7. It starts one thread for each pair of neighbours. Thread i should add 1 to the count of its pair, characters i and i + 1. The count of the pair a then b stands in place <code>a * 9 + b</code> of <code>c</code>, so Output shows it in row a and column b. Some pairs come more than once, so add with <code>cuda.atomic.add</code>.</p>',
    help: ['Which two characters does thread i look at? Read both from <code>x</code>.', '<code>a = x[i]</code> and <code>b = x[i + 1]</code>. Then add 1 to place <code>a * 9 + b</code> of <code>c</code> with <code>cuda.atomic.add</code>.'],
    outline: ['a is the character at i, b the one at i + 1', 'add 1 to place a * 9 + b of c with cuda.atomic.add'],
    program: GIVEN,
    wanted: C,
    shows: SHOWS_COUNTS,
    explain(got) {
      if (got.length !== 81) return 'Output should show the 9 rows of 9 counts, and nothing else.';
      if (same(got, C)) return '';
      if (got.every(n => n === 0)) return 'Every count is 0. Does each thread add 1 to place <code>a * 9 + b</code> of <code>c</code>, with a the character at i and b the one at i + 1?';
      if (same(got, transposed(C))) return 'The counts are in the wrong places: the 3 pairs t then h are counted in row h, column t. Is the place <code>a * 9 + b</code>, with a the character at i?';
      const total = sum(got);
      if (total !== sum(C)) return `The counts add up to ${total}. The text has ${sum(C)} pairs of neighbours, one for each thread. Does each thread add 1 to one count, with <code>cuda.atomic.add</code>?`;
      return `The counts add up to ${sum(C)}, but some are in the wrong place. Is a the character at i, b the one at i + 1, and the place <code>a * 9 + b</code>?`;
    },
    refuse: source => /cuda\.atomic\.add/.test(source) ? '' : 'The pair t then h comes 3 times, so several threads add to the same count. Add with <code>cuda.atomic.add</code>, so that no addition is lost.',
    again: {...sentence, wanted: counts(OTHER_TEXT), words: 'The counts are right for this sentence, but not for others. Let the kernel count the pairs in <code>x</code>.'},
    answer: COUNTED,
    why: 'Each of the 45 threads adds 1 to the count of its own pair.',
    pass: 'Row 7, the row of t, shows that t came before a space 4 times, before e once and before h 3 times.',
  }, {
    id: 'probabilities',
    title: 'Probabilities',
    goal: `<p>The counts say which character often comes next. Turn each row into probabilities: divide each count by the total of its row, so that the row adds up to 1. Write a second kernel, <code>probs(c, p)</code>, with one thread for each of the 9 rows, and start it with 9 threads. <code>p</code> is an array of 81 numbers on the GPU, made from <code>np.zeros(81)</code>. Without a type, <code>np.zeros</code> holds decimal numbers of 8 bytes each. To print the probabilities in percent, end the program with these three lines:</p>
<ul>${SHOW_P.trimEnd().split('\n').map(line => `<li><code>${line}</code></li>`).join('')}</ul>`,
    help: ['Thread r works on row r. Its counts stand in places r * 9 to r * 9 + 8 of <code>c</code>.', 'First add up the 9 counts of row r into <code>t</code>. Then, in a second loop, store each count divided by <code>t</code> into the same place of <code>p</code>.'],
    outline: ['a kernel probs(c, p): thread r adds up the counts of row r into t', 'it stores each count of row r divided by t into p', 'p is an array of 81 zeros on the GPU', 'start probs with 9 threads, then print p in percent'],
    lines: 9,
    wanted: percents(P),
    shows: SHOWS_P,
    explain(got) {
      if (got.length !== 81) return 'The last 9 lines of Output should show 81 probabilities in percent, 9 rows of 9. If a row shows <code>nan</code>, a count was divided by 0: does thread r add up all 9 counts of its row first, and divide in a second loop?';
      if (same(got, percents(P))) return '';
      if (got.every(n => n === 0)) return 'Every probability is 0. Does each of the 9 threads store into <code>p</code> the counts of its row, each divided by the total of the row?';
      if (same(got, C.map(n => n * 100))) return 'Output shows each count times 100. Divide each count by the total of its row.';
      if (got.every(v => v === 0 || v === 100)) return 'Every probability is 0% or 100%, so <code>p</code> kept only whole numbers. Is <code>p</code> made from <code>np.zeros(81)</code>, which holds decimal numbers, and does the kernel divide with <code>/</code>?';
      const r = Array.from({length: 9}, (_, r) => r).find(r => Math.abs(sum(got.slice(9 * r, 9 * r + 9)) - 100) > 2);
      if (r !== undefined) return `Row ${r} adds up to ${sum(got.slice(9 * r, 9 * r + 9))}%, and each row should add up to 100%. Does thread r add up the 9 counts of row r into <code>t</code>, and divide each of them by <code>t</code>?`;
      return 'Each row adds up to 100%, but some numbers differ. Does thread r divide each count of row r by the total of row r, and store it into the same place of <code>p</code>?';
    },
    refuse: source => /^probs\[\s*(1\s*,\s*9|9\s*,\s*1)\s*\]/m.test(source) ? '' : 'Start the kernel <code>probs</code> with 9 threads, one for each row: <code>probs[1, 9](c, p)</code>.',
    again: {...sentence, wanted: percents(probabilities(counts(OTHER_TEXT))), words: 'The probabilities are right for this sentence, but not for others. Let the kernel work them out from the counts in <code>c</code>.'},
    answer: PROBABLE,
    why: 'Each of the 9 threads adds up its row once, then divides its 9 counts by that total.',
    pass: 'After t comes a space with a probability of 50%, h with 38% and e with 12%.',
  }, {
    id: 'choose',
    title: 'Choose the next characters',
    goal: `<p>Now let the model write. It starts with t, and chooses 13 more characters, each from the row of the character before. It chooses at random, but by the probabilities. For this it takes a random number r between 0 and 1. It adds up the probabilities of the row in order, a running total. The chosen character is the first one whose running total is above r. So a character with a probability of 50% is chosen for half of all r.</p>
<p>Here the random numbers are given in <code>rs</code>, at the start of the program, so that the result can be checked. Do this step in Python on the CPU, with the probabilities in <code>q</code>. Keep the numbers of the characters in a list <code>ks</code> that begins with the t. Print the text, and then <code>ks</code> on the last line.</p>`,
    help: ['For each r, start with <code>s = 0.0</code> and <code>m = 0</code>. Add the probabilities of row <code>k</code> to <code>s</code> one by one. Each time <code>s</code> is still at most r, the choice is at least the next character, so <code>m = j + 1</code>.', 'A loop over the first 8 characters is enough: when all 8 running totals are at most r, <code>m</code> is 8, the u. After each choice, <code>k</code> becomes <code>m</code> and goes into <code>ks</code>.'],
    outline: ['k is the place of "t" in chars, and ks = [k]', 'for each r in rs: a running total s over row k of q', 'm is j + 1 for each j whose running total is at most r', 'k = m, and add k to ks', 'print the text of ks, then print ks'],
    lines: 1,
    wanted: KS,
    shows: `${textOf(KS)}\n[${KS.join(', ')}]`,
    explain: chosen('Does <code>m</code> become <code>j + 1</code> each time the running total is at most r?'),
    again: random,
    answer: CHOSEN,
    why: 'For each r, <code>m</code> counts the characters whose running total is at most r. That is the place of the first one above r.',
    pass: `The model wrote ${quote(KS)}. Each pair of neighbours in it comes from the sentence, but the text is new.`,
  }, {
    id: 'choose-on-gpu',
    title: 'Choose on the GPU',
    goal: '<p>In a large model the probabilities are made on the GPU. Copying them to the CPU for every character takes time. Let a kernel <code>pick(p, r, n, ks)</code> choose the character, with one thread. Keep the characters in an array <code>ks</code> of 14 numbers on the GPU, with the t in place 0. Launch <code>pick</code> once for each new character n, from 0 to 12. It reads the character before from <code>ks[n]</code>, and stores its choice in <code>ks[n + 1]</code>. Each launch needs the choice of the launch before, so the launches come one after another. Copy <code>ks</code> to the CPU once, after the loop, and print the text and that copy.</p>',
    help: ['The kernel does for one r what the loop over j did in step 3. Which character does it start from, and where does its choice go?', 'In <code>pick</code>: <code>k = ks[n]</code>, then the running total over row k of <code>p</code>, then <code>ks[n + 1] = m</code>. On the CPU: <code>g = np.zeros(14, np.int64)</code>, <code>g[0]</code> is the place of t, and <code>ks = cuda.to_device(g)</code>.'],
    outline: ['a kernel pick(p, r, n, ks) with the running total of step 3', 'it starts from k = ks[n] and stores m in ks[n + 1]', 'ks: 14 numbers on the GPU, with the place of t in place 0', 'launch pick[1, 1] for n from 0 to 12, with r = rs[n]', 'after the loop, copy ks once, and print the text and that copy'],
    lines: 1,
    wanted: KS,
    shows: `${textOf(KS)}\n[${KS.join(' ')}]`,
    explain: chosen('Does <code>pick</code> store its choice in <code>ks[n + 1]</code>, and does <code>m</code> become <code>j + 1</code> each time the running total is at most r?'),
    refuse: source => LAUNCH_IN_LOOP(source) || COPY_ONCE(source) || ON_DEVICE(source),
    again: random,
    answer: ON_THE_GPU,
    why: 'Each launch chooses one character from the probabilities on the GPU, and keeps it in <code>ks</code> for the next launch.',
    pass: 'The same text, from 13 launches and one copy at the end. <code>pick</code> read the probabilities on the GPU.',
  }, {
    id: 'one-byte',
    title: 'The model in one byte each',
    goal: '<p>The table <code>p</code> holds 81 numbers of 8 bytes each, 648 bytes. But the counts are small whole numbers, so each fits into one byte: 81 bytes. Keep the counts on the GPU as <code>np.int8</code>, in place of <code>p</code>: make the array with <code>np.array(h, np.int8)</code>, and copy it to the GPU. Let <code>pick</code> work out the probabilities of its row from the counts, as <code>probs</code> did, and leave out <code>probs</code>. The text should stay the same.</p>',
    help: ['<code>pick</code> needs the total of row k first. Then it divides each count by that total as it adds to the running total.', 'In <code>pick</code>: <code>t</code> adds up the 9 counts of row k, then <code>s += b[k * 9 + j] / t</code>. On the CPU: <code>b = np.array(h, np.int8)</code>, <code>c8 = cuda.to_device(b)</code>, and launch <code>pick</code> with <code>c8</code>.'],
    outline: ['b: the counts h as np.int8, copied to the GPU', 'pick adds up the 9 counts of row k into t', 'its running total adds each count divided by t', 'launch pick with the counts in one byte, and leave out probs'],
    lines: 1,
    wanted: KS,
    shows: `${textOf(KS)}\n[${KS.join(' ')}]`,
    explain: chosen('Does <code>pick</code> store its choice in <code>ks[n + 1]</code>, and does it divide each count by the total of its row?', 'Does the running total add each count of row <code>k</code> divided by <code>t</code>, the total of row <code>k</code>? And does <code>m</code> become <code>j + 1</code> each time the running total is at most <code>r</code>?'),
    refuse(source) {
      const earlier = LAUNCH_IN_LOOP(source) || COPY_ONCE(source) || ON_DEVICE(source);
      if (earlier) return earlier;
      const [table = ''] = launchIn(source);
      if (!inBytes(source, table)) return 'Keep the counts in one byte each: make an array of <code>np.int8</code> from them, copy it to the GPU, and launch <code>pick</code> with it.';
      if (/^\s*probs\[/m.test(source)) return 'The probabilities need not be kept now. Leave out the launch of <code>probs</code>, and let <code>pick</code> work out the probabilities of its row from the counts.';
      return '';
    },
    again: random,
    answer: IN_BYTES,
    why: 'The table on the GPU is now 81 counts of one byte. <code>pick</code> turns one row into probabilities as it chooses.',
    pass: `Your model writes ${quote(KS)} from 81 bytes on the GPU. While it writes, nothing comes back to the CPU until the 14 numbers of the text.`,
  }],
};
