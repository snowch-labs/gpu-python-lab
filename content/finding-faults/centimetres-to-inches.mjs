// SPDX-License-Identifier: MIT
const LENGTHS = ['10, 25, 30, 42, 50', '63, 75, 80, 97, 120'], OTHER = '12, 26, 35, 47, 51';
const inches = rows => rows.join(', ').split(', ').map(n => (n / 2.54).toFixed(1));
// The page reads whole numbers from Output, so 3.9 counts as 3 and 9. The two at the end are the count and the 10.
const numbers = rows => [...inches(rows).flatMap(n => n.split('.').map(Number)), 10, 10];
const wanted = numbers(LENGTHS), program = `from numba import cuda
import numpy as np

@cuda.jit
def inch(cm, out):
    i = cuda.grid(1)
    out[i] = cm[i] // 2.54

cm = np.array([
${LENGTHS.map(row => '  ' + row).join(',\n')}
])
marks = np.full(10, -1, np.float32)
out = cuda.to_device(marks)
inch[2, 4](cuda.to_device(cm), out)
got = out.copy_to_host()
want = cm / 2.54
same = got == want
print(got.round(1))
print(same.sum(), 'of 10 agree')
`;
export default {
  id: 'centimetres-to-inches', kind: 'task', title: 'Three faults in one program',
  objective: 'Find and mend three faults, with the help of marks and a test.',
  intro: '<p>This program changes ten lengths from centimetres to inches. One inch is 2.54 centimetres. The program marks every place with -1 first, and it tests its results against the CPU. At the end it prints how many of the ten results agree.</p>',
  program,
  fix: {
    goal: `<p>The program has three faults, one of each kind. Mend them, so that:</p>
<ul>
<li>all ten places have a result</li>
<li>the results keep what comes after the decimal point</li>
<li>the test allows for rounding, and says that 10 of 10 agree</li>
</ul>
<p>The line that works out <code>want</code> is right already.</p>`,
    program, wanted, lines: 2, shows: `[${inches(LENGTHS).map(n => n.padStart(4)).join(' ')}]\n10 of 10 agree`,
    again: {find: new RegExp(LENGTHS[0]), put: OTHER, wanted: numbers([OTHER, LENGTHS[1]]), words: 'The results are right, but the program is wrong for other lengths. Let the kernel work out each result from <code>cm</code>.'},
    // Says what is still wrong, from the numbers that the program printed.
    explain(got) {
      if (got.at(-1) !== 10 || got.length < 12) return 'The page looks for ten results, and for the line that says how many agree. Leave the last two lines as they are.';
      if (got.includes(-1)) return 'Some places still show the mark -1, so no thread stored a result there. How many threads does the program start, and how many places are there?';
      if (got.length === 12) return 'All ten places have a result, but every result is a whole number. Look at the way the kernel divides.';
      if (String(got.slice(0, -2)) === String(wanted.slice(0, -2))) return `The ten results are right now, but the test says that only ${got.at(-2)} agree. The two types round in different places. Which call allows for that?`;
      return 'Every place has a result, but the results are not right yet. One inch is 2.54 centimetres.';
    },
    refuse(source) {
      const lines = source.replace(/#.*/g, ''), [test = ''] = lines.match(/^same\s*=.*(?:\n[ \t].*)*/m) ?? [];
      if (!/^want\s*=\s*cm\s*\/\s*2\.54\s*$/m.test(lines)) return 'The line that works out <code>want</code> is right. Leave this line as it was, so that the test has something to compare with.';
      return /\bgot\b/.test(test) && /\bwant\b/.test(test) ? '' : 'The test has to compare <code>got</code> with <code>want</code>. Keep both names in the line that works out <code>same</code>.';
    },
    solution: [['cm[i] // 2.54', 'cm[i] / 2.54'], ['inch[2, 4]', 'inch[2, 5]'], ['same = got == want', 'same = np.isclose(got, want)']],
    pass: 'You found a missing result, a wrong operator and a test that was too strict. You can use the same steps for any kernel: mark, run, compare.',
  },
  done: 'This was the last page of the chapter “Finding faults in a kernel”. You can find out where a kernel goes wrong, and tell a fault from rounding.',
};
