// SPDX-License-Identifier: MIT
// The rules for lesson text that a machine can check, and the check of a mended program with a
// stand-in for the simulated GPU. It needs no runtime.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {COURSE} from '../content/course.mjs';
import {answerTo, friendly, missed, missingWait, solved} from '../src/answer.mjs';
import {check, waitHint} from '../src/check.mjs';

const units = COURSE.chapters.flatMap(chapter => chapter.units), lessons = units.filter(unit => !unit.isTask);
// Every text that a learner reads: [where, text without tags]. Programs are not text.
const SKIP = new Set(['program', 'choices', 'right', 'wanted', 'id', 'key', 'folder', 'kind', 'solution', 'find', 'put', 'chapter', 'map', 'show', 'mark', 'repository', 'number', 'look', 'chapters', 'answer']);
function* texts(item, where) {
  if (typeof item === 'string') yield [where, item];
  else if (Array.isArray(item)) for (const [i, part] of item.entries()) yield* texts(part, `${where}[${i}]`);
  else if (item && typeof item === 'object') for (const [key, part] of Object.entries(item)) if (!SKIP.has(key)) yield* texts(part, `${where}.${key}`);
}
const all = [...texts(COURSE, 'course'), ...COURSE.plan.flatMap((part, i) => [...texts(part.chapters, `plan[${i}]`)]), ...COURSE.chapters.flatMap(({title, lead}) => [['chapter', title], ['chapter', lead]]), ...units.flatMap(unit => [...texts(unit, unit.key)])];
const sentences = text => text.replace(/<\/(p|li|h3|strong)>/g, '\n').replace(/<code>.*?<\/code>/g, 'code').replace(/<[^>]+>/g, '').split(/(?<=[.!?:])\s|\n/).filter(Boolean);

test('sentences are short, with no dashes for punctuation', () => {
  assert.ok(all.length > 100);
  for (const [where, text] of all) {
    assert.doesNotMatch(text.replace(/<code>.*?<\/code>/g, ''), /[\u2013\u2014;]| - /, where);
    for (const sentence of sentences(text)) assert.ok(sentence.split(/\s+/).length <= 30, `${where}: ${sentence}`);
  }
});
test('the HTML of a text is whole, plain and without styles', () => {
  for (const [where, whole] of all) {
    // The introduction may hold one still picture, with words for a learner who cannot see it.
    const text = where.endsWith('.intro') ? whole.replace(/<figure class="intro-picture"><svg class="gpu-map" viewBox="[\d ]+" role="img" aria-label="[^"]{40,}">([\s\S]*?)<\/svg>\n<figcaption>(.*?)<\/figcaption><\/figure>/, (_, drawing, caption) => {
      const inside = [];
      for (const [tag, end, name, rest] of drawing.matchAll(/<(\/?)([a-zA-Z0-9]+)([^>]*)>/g)) {
        assert.ok(['defs', 'marker', 'path', 'rect', 'circle', 'text', 'g'].includes(name), `${where}: ${tag}`);
        assert.doesNotMatch(rest, /\b(style|on\w+|href)=/, `${where}: ${tag}`);
        if (end) assert.equal(inside.pop(), name, where); else if (!rest.endsWith('/')) inside.push(name);
      }
      assert.deepEqual(inside, [], where);
      return `<p>${caption}</p>`;
    }) : whole;
    const open = [];
    for (const [, end, name, rest] of text.matchAll(/<(\/?)([a-z0-9]+)([^>]*)>/g)) {
      assert.ok(['p', 'ul', 'ol', 'li', 'strong', 'em', 'code', 'h3', 'a'].includes(name), `${where}: ${name}`);
      if (end) assert.equal(open.pop(), name, where); else open.push(name);
      assert.match(rest, /^( class="(?:takeaway|small)"| href="[^"]+")?$/, where);
    }
    assert.deepEqual(open, [], where);
    assert.doesNotMatch(text.replace(/<\/?[a-z0-9]+[^>]*>/g, ''), /<|&(?!lt;|gt;|amp;)/, where);
  }
});
test('every topic is explained in the lesson that it leads to, and stands in one lesson only', () => {
  const topics = units.flatMap(unit => (unit.topics ?? []).map(topic => [topic, unit]));
  assert.ok(topics.length > 40);
  assert.equal(new Set(topics.map(([topic]) => topic)).size, topics.length);
  for (const [topic, unit] of topics) {
    const {intro, places = [], after = '', fix, objective, title} = unit, told = [title, objective, intro, ...places.map(({say}) => say), after, fix.pass].join(' ').replace(/<[^>]+>/g, '').toLowerCase();
    assert.ok(told.includes(topic.replace(/ \(.*\)$/, '').toLowerCase()), `${unit.key}: ${topic}`);
  }
  // Every chapter has topics, and the examples on the home page are among them.
  for (const {folder, units} of COURSE.chapters) assert.ok(units.some(({topics}) => topics?.length), folder);
  for (const example of COURSE.examples) assert.ok(topics.some(([topic]) => topic === example), example);
});
test('a phone shows every program line whole', () => {
  for (const unit of units) for (const program of [unit.program, unit.fix.program, solved(unit.fix)]) {
    assert.ok(program.endsWith('\n') && !program.includes('\t'));
    for (const line of program.split('\n')) assert.ok(line.length <= 35, `${unit.key}: ${line}`);
  }
});
test('every lesson has all its parts, and every number of a line is in its program', () => {
  for (const lesson of lessons) {
    const count = lesson.program.trimEnd().split('\n').length;
    for (const part of ['title', 'objective', 'intro', 'question', 'mapIntro', 'after', 'tryIt', 'done']) assert.ok(lesson[part], `${lesson.key}: ${part}`);
    assert.deepEqual(Object.keys(lesson.why).sort(), ['', ...Object.keys(lesson.choices)].sort(), lesson.key);
    assert.ok(lesson.choices[lesson.right], lesson.key);
    assert.equal(new Set(Object.values(lesson.choices)).size, 3, lesson.key);
    for (const [letter, text] of Object.entries(lesson.why)) assert.match(text, letter === lesson.right ? /^<strong>Yes, / : letter ? new RegExp(`^<strong>Not quite: it is ${lesson.right}\\.`) : new RegExp(`^<strong>The answer is ${lesson.right}\\.`), lesson.key);
    // The page writes the line before the text of its step.
    for (const {from, to, say} of lesson.places) if (from === to) assert.doesNotMatch(say, new RegExp(`\\b[Ll]ine ${from}\\b`), `${lesson.key}: the text of line ${from} names its own line again`);
    for (const {from, to} of lesson.places) assert.ok(from >= 1 && from <= to && to <= count, `${lesson.key}: ${from}-${to}`);
    for (const [from, to] of lesson.look) assert.ok(from <= to && to <= count, lesson.key);
    assert.ok(lesson.fix.hints.length && lesson.fix.pass && lesson.fix.goal, lesson.key);
    assert.notEqual(solved(lesson.fix), lesson.program, `${lesson.key}: the example mends it`);
    for (const [, line] of answerTo(lesson.fix)) for (const hint of lesson.fix.hints) assert.ok(!hint.includes(line.trim()), `${lesson.key}: a hint holds the answer`);
  }
});
test('each change of an answer is one place in the program, and leaves the lines before it where they are', () => {
  for (const {key, fix} of units) {
    for (const [from, to] of fix.solution) {
      assert.equal(fix.program.split(from).length, 2, `${key}: ${from}`);
      assert.equal(from.split('\n').length, to.split('\n').length, key);
    }
    for (const [line, code] of answerTo(fix)) assert.ok(solved(fix).split('\n')[line - 1].includes(code.split('\n')[0]), key);
    assert.match(fix.program, fix.again.find, `${key}: the check has other numbers for it`);
  }
});
test('names of pages have no number, so that a lesson can move', () => {
  assert.equal(new Set(units.map(({id}) => id)).size, units.length);
  for (const {id, chapter} of units) assert.doesNotMatch(id + chapter.folder, /\d/);
});
test('only a changed program that is wrong counts as a try', () => {
  let work = {};
  const run = source => work = missed(work, source, 'a\n');
  assert.deepEqual(['a', 'b', 'b\n', 'c', 'a'].map(source => run(source).misses), [0, 1, 1, 2, 3]);
});
test('an error is one line with its place in the learner\'s program', () => {
  const error = 'Traceback (most recent call last):\n  File "/lib/x.py", line 90, in run\n  File "program.py", line 7, in <module>\n    store(1)\n  File "/lib/numba/y.py", line 4, in z\nNameError: name \'x\' is not defined\n';
  assert.deepEqual(friendly(error), {line: 7, text: "NameError: name 'x' is not defined"});
  assert.deepEqual(friendly('  File "program.py", line 2\n    a b\nSyntaxError: invalid syntax'), {line: 2, text: 'SyntaxError: invalid syntax'});
  assert.deepEqual(friendly('odd'), {line: null, text: 'odd'});
});
const say = replies => async () => ({output: '', error: '', ...replies.shift()});
test('a missing wait that the runtime found is not called a Python error, and the hint names its two lines', async () => {
  // The message as runtime-gpu v0.1.0-rc.7 gives it, in a loop where the earlier work is on the later line.
  const error = 'MissingWait: program.py, lines 31 and 29: a copy to the GPU in stream 1 and a read from the disk into a pinned buffer use the same array, and nothing makes the second wait for the first. On a real GPU the two can run at the same time.\n';
  assert.deepEqual(missingWait(error), {first: 31, second: 29});
  assert.deepEqual([missingWait('MissingWait: something new'), missingWait('File "program.py", line 3\nNameError: x')], [{first: null, second: null}, null]);
  for (const id of ['missing-wait', 'read-the-file-once']) {
    const unit = units.find(item => item.id === id), {pass, text} = await check(unit, solved(unit.fix), say([{output: unit.fix.wanted + '\n', error}]));
    assert.equal(pass, false, id);
    assert.doesNotMatch(text, /Python stopped|error at line/, id);
    assert.match(text, /missing wait/, id);
    assert.match(text, /Lines 31 and 29 use the same array, and nothing makes line 29 wait for line 31\./, id);
  }
  // One line that races with itself in two turns of a loop, and a message the course cannot read.
  assert.match(waitHint({first: 77, second: 77}), /Line 77 uses the same array in two turns of the loop/);
  assert.doesNotMatch(waitHint({first: 77, second: 77}), /line 77 wait for line 77/);
  const unit = units.find(item => item.id === 'missing-wait'), odd = await check(unit, solved(unit.fix), say([{error: 'MissingWait: something new'}]));
  assert.deepEqual([odd.pass, /missing wait/.test(odd.text), /Python stopped|error at line|the two/.test(odd.text)], [false, true, false]);
});
test('the second check of every program to mend changes one place of it', () => {
  for (const {key, fix} of units) if (!fix.again.find.global) assert.equal(fix.program.match(new RegExp(fix.again.find.source, fix.again.find.flags + 'g'))?.length, 1, key);
});
test('the check: right, wrong, refused, an error, too long, no compiler, and an answer that only prints', async () => {
  const [unit] = lessons, {fix} = unit, good = solved(fix), wanted = {output: fix.wanted + '\n'}, again = {output: fix.again.wanted + '\n'};
  assert.equal((await check(unit, good, say([wanted, again]))).pass, true);
  const first = await check(unit, fix.program, say([{output: '[0 0 0 0]\n'}]));
  assert.deepEqual([first.pass, first.text], [false, fix.hints[0]]);
  assert.equal((await check(unit, fix.program, say([{output: 'x'}]), 9)).text, fix.hints.at(-1));
  assert.match((await check(unit, good, say([{error: 'File "program.py", line 3\nNameError: x'}]))).text, /error at line 3/);
  assert.match((await check(unit, good, say([{late: true}]))).text, /20 seconds/);
  assert.equal((await check(unit, good, say([{problem: 'No network.'}]))).text, 'No network.');
  assert.deepEqual([(await check(unit, good, say([wanted, wanted]))).pass, (await check(unit, good, say([wanted, {error: 'x'}]))).pass], [false, false]);
});
test('chapter 4 lets a learner print more, and keeps its tests as they are', async () => {
  const unit = id => units.find(item => item.id === id), more = text => ({output: `[ 32.   50.   69.8  98.6]\n[ 1 2 3]\n${text}\n`});
  for (const id of ['rounding', 'centimetres-to-inches']) {
    const {fix} = unit(id), good = solved(fix), wanted = fix.shows ?? fix.wanted, other = {output: Array.isArray(fix.again.wanted) ? fix.again.wanted.join(' ') : fix.again.wanted};
    assert.equal((await check(unit(id), good, say([more(wanted), other]))).pass, true, id);
    assert.equal(fix.refuse(good), '');
  }
  assert.ok(unit('rounding').fix.refuse(solved(unit('rounding').fix).replace('c * 9 / 5 + 32\nprint', 'got\nprint')));
  const {fix} = unit('centimetres-to-inches'), good = solved(fix);
  assert.ok(fix.refuse(good.replace('np.isclose(got, want)', 'got == got')));
  assert.ok(fix.refuse(good.replace('want = cm / 2.54', 'want = got')));
  assert.equal(fix.refuse(good.replace('same = np', 'same=np').replace('want = cm / 2.54', 'want=cm/2.54')), '');
  assert.equal(fix.refuse(good.replace('np.isclose(got, want)', 'abs(got - want) < 0.001')), '');
  assert.ok(unit('outside-store').fix.refuse(solved(unit('outside-store').fix).replace('room[1:5]', 'room[0:4]')));
});
test('the compiled kernels are those of the programs in the course', () => {
  const ready = Object.keys(JSON.parse(readFileSync(new URL('../content/ready.json', import.meta.url))));
  // One for each different kernel in the programs, those to mend and their answers. A program that
  // only copies has none.
  const kernels = new Set([...units.flatMap(({program, fix}) => [program, fix.program, solved(fix)]), ...COURSE.projects.flatMap(({steps}) => steps.flatMap(({program, answer}) => [program, answer]))].filter(source => source.includes('@cuda.jit')).map(source => /@cuda\.jit\n[^]*?\n\n(?=\w)/.exec(source)[0]));
  assert.ok(ready.length >= kernels.size, `${ready.length} ready, ${kernels.size} kernels: run tools/ready.mjs`);
});

test('Manuals: every call is whole, its example is in its trial program, and a lesson lists the calls of its programs', async () => {
  const {CALLS, REFERENCE} = await import('../content/manuals.mjs'), {callReference} = await import('../src/shell/manuals.mjs');
  callReference(REFERENCE);
  for (const {id, find, example, trial, shows, note = '', what} of CALLS) {
    // In a kernel the lines stand further in than in the example.
    const flat = text => text.replace(/^ +/gm, '');
    assert.ok(find.test(example), `${id}: the example shows the call`);
    assert.ok(flat(trial).includes(flat(example)), `${id}: the trial program holds the example`);
    assert.ok(shows, id);
    for (const text of [what, note]) assert.ok(text.split(/(?<=[.:])\s/).every(line => line.split(' ').length <= 20), `${id}: ${text}`);
  }
  // A call of our lessons that Manuals does not know.
  const known = CALLS.map(({find}) => new RegExp(find.source, find.flags.replace('g', '') + 'g'));
  for (const {key, program = '', fix} of COURSE.chapters.flatMap(({units}) => units)) {
    const rest = known.reduce((text, find) => text.replace(find, ''), `${program}\n${fix.program}`);
    assert.deepEqual(rest.match(/\b(cuda|np)\.\w+|\.\w+\(/g) ?? [], [], `${key}: a call that is not in Manuals`);
  }
});

test('help(): the Manuals entries\' own words for the runtime, on from the pin of runtime-gpu v0.1.0-rc.8', async () => {
  const {CALLS, HELP, HELP_DOCS, REFERENCE, helpHint} = await import('../content/manuals.mjs');
  // Every entry on Numba's kernel and host pages has words for help(), except the launch, which is no object.
  const numba = CALLS.filter(({docs}) => /\/cuda-reference\/(kernel|host)\.html/.test(docs));
  assert.deepEqual(numba.filter(({inHelp}) => !inHelp).map(({id}) => id), ['launch']);
  assert.equal(numba.length, 21);
  const objects = Object.keys(HELP_DOCS);
  assert.equal(objects.length, 19, 'threadIdx.x and threadIdx.y share one object');
  for (const call of CALLS.filter(({inHelp}) => inHelp)) {
    const object = call.object ?? `numba.${call.inHelp}`;
    assert.ok(/^numba(\.\w+)+$/.test(object) && object.endsWith(`.${call.inHelp.split('.').at(-1)}`), call.id);
    assert.ok(HELP_DOCS[object].includes(`${call.what} ${call.note}\n\nFor example:\n\n`), call.id);
    assert.ok(HELP_DOCS[object].includes((call.helpExample ?? call.example).replace(/^/gm, '    ')), call.id);
    // A method of the learner's own object: the hint makes one, so it works as typed in any program.
    if (call.helpAs) {
      assert.ok(/^cuda\.(event|current_context)\(\)\.\w+$/.test(call.helpAs) && call.helpAs.endsWith(`.${call.inHelp.split('.').at(-1)}`), call.id);
      assert.match(helpHint(call), /^In your program, help\(cuda\.\w+\(\)\.\w+\) shows this too\.$/, call.id);
    } else assert.ok(call.inHelp.startsWith('cuda.'), `${call.id}: needs helpAs`);
    if (call.helpExample) assert.ok(call.trial.includes(call.helpExample), call.id);
  }
  for (const text of Object.values(HELP_DOCS)) assert.doesNotMatch(text, /https?:/);
  // The hint in Manuals comes with the words: only with HELP.
  const hinted = REFERENCE.calls.filter(({note = ''}) => / help\(/.test(note)).map(({id}) => id);
  assert.deepEqual(hinted, HELP ? CALLS.filter(({inHelp}) => inHelp).map(({id}) => id) : []);
  // runtime-gpu takes docs from v0.1.0-rc.8 on: HELP goes on with that pin.
  const tag = JSON.parse(readFileSync(new URL('../runtime.json', import.meta.url))).runtimes[0]?.tag ?? '';
  if (tag) assert.equal(HELP, !/^runtime-gpu-v0\.1\.0-rc\.[1-7]$/.test(tag), `runtime.json pins ${tag}: set HELP in content/manuals.mjs`);
});

test('chapter 3 refuses a barrier in the wrong place, and takes right programs in other forms', () => {
  const unit = id => units.find(item => item.id === id).fix, bar = '    cuda.syncthreads()\n';
  const says = (id, change) => { const before = solved(unit(id)), after = change(before); assert.notEqual(after, before, id); return unit(id).refuse(after); };
  const swap = (from, to) => text => { assert.ok(text.includes(from), from); return text.replace(from, to); };
  const rename = (from, to) => text => text.replace(new RegExp(`\\b${from}\\b`, 'g'), to), both = (...steps) => text => steps.reduce((now, step) => step(now), text);
  for (const id of ['another-result', 'block-memory', 'block-total', 'skipped-barrier', 'warmer-than-average']) {
    assert.equal(unit(id).refuse(solved(unit(id))), '', id);
    assert.equal(says(id, text => text.replaceAll('syncthreads()', 'syncthreads( )  # wait')), '', id);
    assert.ok(says(id, text => text.replaceAll(bar, '')), `${id} without a barrier`);
    assert.ok(says(id, text => text.replaceAll(bar, '    if t == 0:\n    ' + bar)), `${id} with a barrier inside an if`);
  }
  const zero = '    if t == 0:\n        s[0] = 0\n', add = '    cuda.atomic.add(s, 0, a[i])\n', mean = '    mean = s[0] // 8\n';
  assert.ok(says('block-memory', swap('    s[t] = a[i]\n' + bar, bar + '    s[t] = a[i]\n')));
  assert.ok(says('block-memory', swap(bar + '    out[i] = s[3 - t]\n', '    out[i] = s[3 - t]\n' + bar)));
  const eggs = '    if a[i] >= 60:\n        cuda.atomic.add(s, 0, 1)\n';
  assert.ok(says('block-total', swap(zero + bar, bar + zero)));
  assert.ok(says('block-total', swap(eggs + bar, bar + eggs)));
  assert.ok(says('block-total', swap(bar + eggs, eggs + bar)));
  assert.equal(says('skipped-barrier', rename('hot', 'n')), '');
  assert.ok(says('skipped-barrier', both(swap(bar, ''), swap('        out[0] = hot[0]\n', '        out[0] = hot[0]\n' + bar))));
  const task = change => says('warmer-than-average', change);
  assert.match(task(swap(zero, '')), /^$/); // the numbers say this
  const solution = solved(unit('warmer-than-average')); assert.ok(solution.includes(mean) && solution.includes(add) && solution.includes(zero));
  assert.match(task(text => text.replace(bar, '').replace(zero, bar + zero)), /sets the total to 0/);
  assert.match(task(text => text.replace(add + bar, add + '    total = s[0]\n' + bar).replace(mean, '    mean = total // 8\n')), /first line that reads/);
  assert.match(task(both(rename('s', 'sum_'), text => text.replace(/(add\(sum_, 0, a\[i\]\)\n)    cuda\.syncthreads\(\)\n/, '$1'))), /first line that reads/);
  assert.match(task(swap(add, '    s[0] += a[i]\n')), /cuda\.atomic\.add/);
  assert.equal(task(swap(zero, '    s[0] = 0\n')), '');
  assert.equal(task(swap(add, '    cuda.atomic.add(\n        s, 0, a[i])\n')), '');
});

test('a project: four or five steps, each begins with the answer of the step before, and its lines are short', () => {
  for (const {key, steps, part, pictures} of COURSE.projects) {
    assert.ok(steps.length >= 4 && steps.length <= 5, key);
    assert.ok(COURSE.plan[part], key);
    for (const [i, {program, answer, help, outline, wanted, again, explain}] of steps.entries()) {
      if (i) assert.equal(program, steps[i - 1].answer, `${key} step ${i + 1}`);
      for (const line of answer.split('\n')) assert.ok(line.length <= 35, `${key} step ${i + 1}: ${line}`);
      // A project without pictures checks a few numbers.
      assert.ok(help.length && outline.length && wanted.length >= (pictures === false ? 1 : 64), key);
      assert.match(answer, again.find, `${key} step ${i + 1}: the second run changes the picture`);
      assert.equal(typeof explain(wanted.slice(0, -1)), 'string');
    }
  }
});
test('the blur project refuses a block total without shared memory, or with a barrier missing', () => {
  const step = COURSE.projects[0].steps[4], bar = '    cuda.syncthreads()\n';
  assert.equal(step.refuse(step.answer), '');
  assert.match(step.refuse(step.program), /shared array/);
  assert.match(step.refuse(step.answer.replace(bar, '')), /sets the shared total to 0/);
  assert.match(step.refuse(step.answer.replace(`add(b, 0, v)\n${bar}`, 'add(b, 0, v)\n')), /reads it/);
  assert.match(step.refuse(step.answer.replace('cuda.atomic.add(b, 0, v)', 'cuda.atomic.add(total, 0, v)')), /No thread adds to the shared array/);
  assert.match(step.refuse(step.answer.replace('cuda.atomic.add(b, 0, v)', 'b[0] += v')), /add to <code>b\[0\]<\/code> without/);
  assert.match(step.refuse(step.answer.replace('cuda.atomic.add(\n            total, 0, b[0])', 'total[0] += b[0]')), /add to <code>total\[0\]<\/code> without/);
  assert.equal(step.refuse(step.answer.replace('    t = cuda', '    # total[0] += v\n    t = cuda')), '', 'a comment is no program');
  assert.match(step.refuse(step.answer.replace('cuda.atomic.add(\n            total, 0, b[0])', 'total[0] = total[0] + b[0]')), /add to <code>total\[0\]<\/code> without/);
  const four = COURSE.projects[0].steps[3];
  assert.equal(four.refuse(four.answer), '');
  assert.match(four.refuse(four.answer.replace('cuda.atomic.add(total, 0, v)', 'total[0] += v')), /without <code>cuda.atomic.add/);
  // A hint about a total of 0 says what the step asks for.
  const zero = [...four.wanted.slice(0, 64), 0];
  assert.match(four.explain(zero), /Each thread should add its pixel/);
  assert.match(step.explain(zero), /thread 0 of each block should add the block total/);
});
test('the project on two GPUs asks for both GPUs, joins on GPU 0 from step 3, and gives its specific hints only for their whole picture', async () => {
  const project = COURSE.projects.find(({id}) => id === 'blur-on-two-gpus'), {PICTURE, blur, seam, twice} = await import('../content/projects/blur-on-two.mjs');
  const [one, two, three, four] = project.steps;
  for (const step of project.steps) assert.equal(step.refuse(step.answer), '', step.id);
  assert.match(one.refuse(one.program), /select_device\(1\)/);
  assert.match(one.refuse(one.answer.replace('cuda.select_device(1)\n', '# cuda.select_device(1)\n')), /select_device\(1\)/, 'a comment is no program');
  assert.match(three.refuse(three.program), /copies 2 arrays/);
  assert.match(four.refuse(four.answer.replace('print(w.copy_to_host())', 'print(oa.copy_to_host())\nprint(w.copy_to_host())')), /copies 2 arrays/);
  assert.match(four.refuse(four.answer.replace('print(w.copy_to_host())', 'print(w)')), /copies nothing/);
  assert.equal(three.refuse(three.answer.replace('print(w.copy_to_host())', '# y = oa.copy_to_host()\nprint(w.copy_to_host())')), '');
  // A program that does all the work on one GPU, with GPU 1 only selected, is refused.
  const alone = one.program.replace('a = cuda.to_device(p)', 'cuda.select_device(1)\na = cuda.to_device(p)');
  for (const step of [two, three]) assert.match(step.refuse(alone), /whole picture/);
  assert.match(four.refuse(alone.replace('print(o.copy', 'blur[2, 32](o, a, 8)\nprint(o.copy')), /whole picture/);
  const halves = one.answer.replace('cuda.select_device(1)\n', '').replace('blur[1, 32](b, ob, 4)', 'cuda.select_device(1)\nblur[1, 32](b, ob, 4)');
  assert.equal(one.refuse(halves), '', 'GPU 1 selected just before its launch is right');
  assert.match(one.refuse(one.answer.replace('blur[1, 32](b, ob, 4)\n', '').replace('blur[1, 32](a, oa, 4)', 'blur[1, 32](a, oa, 4)\nblur[1, 32](b, ob, 4)')), /only on GPU 0/);
  assert.match(one.refuse(one.answer.replace('cuda.select_device(1)\n', 'cuda.select_device(1)  # GPU 1\n').replace('blur[1, 32](a, oa, 4)\n', '')), /only on GPU 1/);
  // The second blur on GPU 0 alone, after the join, is refused. So is a whole slice of p, and a wider start.
  assert.match(four.refuse(three.answer.replace('print(w.copy_to_host())', 'w2 = cuda.device_array_like(w)\nblur[2, 32](w, w2, 8, 0)\nprint(w2.copy_to_host())')), /\[1, 32\]/);
  assert.match(four.refuse(three.answer.replace('print(w.copy_to_host())', 'w2 = cuda.device_array_like(w)\nblur[1, 32](w, w2, 8, 0)\nprint(w2.copy_to_host())')), /2 times with GPU 0 selected, and once with GPU 1/);
  assert.match(two.refuse(two.answer.replace('p[:5]', 'p[:]')), /whole picture/);
  // A start inside a loop counts twice, and a GPU that blurs the other half again is refused.
  assert.match(four.refuse(three.answer.replace('print(w.copy_to_host())', 'w2 = cuda.device_array_like(w)\nfor f in (0, 4):\n    blur[1, 32](w, w2, 8, f)\nprint(w2.copy_to_host())')), /3 times with GPU 0/);
  assert.match(three.refuse(three.answer.replace('w = cuda.device_array_like(p)', 'c = cuda.to_device(p[3:])\noc = cuda.device_array_like(c)\nblur[1, 32](c, oc, 5, 1)\nw = cuda.device_array_like(p)').replace('w[4:].copy_to_device(ob[1:])', 'w[4:].copy_to_device(oc[1:])')), /2 times with GPU 0 selected. In this step each GPU blurs its own half once/);
  // 32 threads in another shape are right. So is a start with names.
  for (const step of project.steps) assert.equal(step.refuse(step.answer.replaceAll('blur[1, 32]', 'blur[2, 16]')), '', step.id);
  assert.equal(one.refuse(one.answer.replace('blur[1, 32](a', 'blur[k, 32](a')), '');
  assert.match(three.refuse(three.answer.replace('w = cuda.device_array_like(p)', 'w = cuda.to_device(p)')), /device_array_like\(p\)/);
  assert.equal(four.refuse(four.answer.replace('blur[1, 32](ob, b, 5, 1)', 'blur[1,32](ob, b, 5, 1)')), '');
  assert.match(one.explain(blur(PICTURE)), /blur on one GPU/);
  assert.match(one.explain([...seam(PICTURE).slice(32), ...seam(PICTURE).slice(0, 32)]), /bottom half stands on top/);
  assert.match(two.explain(seam(PICTURE)), /picture of step 1/);
  assert.match(four.explain(blur(PICTURE)), /blurred once/);
  assert.match(one.explain(PICTURE.slice(0, 32)), /shows 32 numbers/);
  // One wrong pixel is no specific mistake: the general hint names it.
  const near = twice(PICTURE).with(27, 1);
  assert.match(four.explain(near), /^Row 3, column 3 of your picture is 1/);
});

test('the notes under the count pictures go when the example changes, even by one blank line', async () => {
  const {countsHtml} = await import('../src/counts.mjs');
  const neighbours = units.find(unit => unit.id === 'neighbours'), {program} = neighbours;
  // A stand-in for one launch: one warp that ran each line once, with 4 requests.
  const lines = program.split('\n').map((_, n) => n + 1), six = [1, 32, 0, 0, 4, 4];
  const launch = {version: 1, lines: lines.map(line => ({line, warpSteps: 1, active: 32, idle: 0, off: 0, requests: 4, cacheLines: 4})), warps: [{warp: 0, lines: Object.fromEntries(lines.map(line => [line, six]))}]};
  const notes = source => (countsHtml(neighbours.counts, [launch], source, program).match(/counts-say/g) ?? []).length;
  assert.ok(notes(program) > 0, 'the example has its notes');
  assert.equal(notes(`${program}   \n\n`), notes(program), 'spaces and blank lines at the end change nothing');
  for (const changed of [`\n${program}`, program.replace('\n\n', '\n'), program.replace('m[0, i]', 'm[i, 0]')]) assert.equal(notes(changed), 0, JSON.stringify(changed.slice(0, 40)));
});

// A stand-in for one launch in the model GPU: one block with `memory` cycles of waiting for memory.
const launchOf = (memory, {blocks = 1, start = 1} = {}) => {
  const issued = 14, value = 39, finishing = 247, cycles = issued + value + memory + finishing;
  const warp = {block: 0, warp: 0, sm: 0, issued, value, memory, turn: 0, unit: 0, barrier: 0, instruction: 0, finishing};
  return {version: 1, cycles, blockCount: blocks, blocks: Array.from({length: blocks}, (_, block) => ({block, sm: block % 2, start: block < 2 ? 1 : start, end: (block < 2 ? 0 : start) + cycles})),
    warps: [warp, {...warp, warp: 4}], timeline: [0, 4].map(id => ({block: 0, warp: id, sm: 0, steps: `IM${'M'.repeat(memory)}${'IVVVVVVV'.repeat(6)}`}))};
};
test('cycles: a program to mend with a goal in cycles passes only below it, and its hint fits what it waits for', async () => {
  const timed = units.filter(({fix}) => fix.cycles?.most);
  assert.equal(timed.length, 7);
  for (const {fix, isTask, key} of timed) {
    const good = solved(fix), right = {output: isTask ? fix.wanted.join(' ') : fix.wanted}, again = {output: isTask ? fix.again.wanted.join(' ') : fix.again.wanted}, unit = {fix, isTask};
    assert.equal((await check(unit, good, say([{...right, cycles: [launchOf(100)]}, again]))).pass, true, key);
    const slow = await check(unit, fix.program, say([{...right, cycles: [launchOf(2500)]}]));
    assert.equal(slow.pass, false, key);
    assert.match(slow.text, /^Output is right, but the program takes 2,800 cycles in this model GPU\. The goal is fewer than [\d,]+\. \S/, key);
    assert.match((await check(unit, good, say([{...right, cycles: []}]))).text, /No launch was counted/, key);
  }
  const {hints} = units.find(({id}) => id === 'turn-each-row').fix.cycles;
  assert.match(hints([launchOf(900, {blocks: 4, start: 1500})]), /wait until another one has ended/);
  assert.match(hints([launchOf(950, {blocks: 4, start: 2})]), /still waits for memory twice/);
});
test('the pictures of cycles: their words go when the example changes, and each state of a warp has its line in the list', async () => {
  const {cyclesHtml} = await import('../src/cycles.mjs');
  const {cycles, program} = units.find(({id}) => id === 'what-a-warp-waits-for'), launches = [launchOf(480)];
  const html = cyclesHtml(cycles, launches, program);
  assert.match(html, /780 cycles/);
  for (const words of ['starts an instruction</span><b>14', 'waits for a result</span><b>39', 'waits for memory</span><b>480', 'waits for its last stores</span><b>247']) assert.ok(html.includes(words), words);
  assert.match(html, /counts-say/);
  assert.doesNotMatch(cyclesHtml(cycles, launches, program.replace('* 2', '* 3'), program), /counts-say/);
  assert.equal(cyclesHtml(cycles, [], program), '');
  const turns = units.find(({id}) => id === 'warps-take-turns');
  assert.match(cyclesHtml(turns.cycles, [launchOf(480), launchOf(480)], turns.program), /warp 4/);
});
test('chapter 6 refuses a fast launch without its barrier, or with a shared array that is too small or too large', async () => {
  const {sharedFault} = await import('../content/shared-places.mjs');
  for (const [id, threads] of [['room-for-a-block', 64], ['turn-each-row', 32]]) {
    const {fix} = units.find(unit => unit.id === id), good = solved(fix), sized = places => good.replace(new RegExp(`\\n        ${threads}, `), `\n        ${places}, `);
    assert.equal(fix.cycles.refuse(good), '', id);
    assert.match(fix.cycles.refuse(good.replace('    cuda.syncthreads()\n', '')), /all threads of the block must wait/, id);
    assert.match(fix.cycles.refuse(good.replace('    cuda.syncthreads()\n', '    # cuda.syncthreads()\n')), /must wait/, id);
    assert.match(fix.cycles.refuse(good.replace('    cuda.syncthreads()\n', '').replace('    s[t] =', '    cuda.syncthreads()\n    s[t] =')), /must wait/, id);
    assert.match(fix.cycles.refuse(sized(threads / 2)), new RegExp(`has only ${threads / 2} places`), id);
    assert.match(fix.cycles.refuse(sized(threads * 2)), /as many as it uses/, id);
    assert.equal(fix.cycles.refuse(sized(`${threads / 8} * 8`)), '', `${id}: a product`);
    assert.equal(fix.cycles.refuse(sized(`8192 // ${8192 / threads}`)), '', `${id}: a division`);
    assert.equal(fix.cycles.refuse(sized('PLACES')), '', `${id}: a name`);
    assert.equal(fix.cycles.refuse(sized(`(${threads},)`)), '', `${id}: a tuple`);
    assert.equal(fix.cycles.refuse(sized('(4 + 4) * 8')), '', `${id}: brackets inside`);
    assert.match(fix.cycles.refuse(sized('(4 + 4) * 8').replace('    cuda.syncthreads()\n', '')), /must wait/, `${id}: brackets inside, no barrier`);
    for (const small of ['(8,)', '8 + 8', '( 4 * 2, )']) assert.match(fix.cycles.refuse(sized(small)), /has only (8|16) places/, `${id}: ${small}`);
    assert.equal(fix.cycles.refuse(good.replace(/^ {4}/gm, '  ')), '', `${id}: two spaces`);
    assert.match(fix.cycles.refuse(good.replace('    cuda.syncthreads()', '    if t == 0:\n        cuda.syncthreads()')), /must wait/, id);
  }
  // Without shared memory there is nothing to refuse.
  assert.equal(sharedFault('def f(a, out):\n    out[i] = a[31 - i]\n', 32), '');
});
test('a comparison is fair only with the same threads, a fresh copy for the second launch, and the right size', async () => {
  const pair = (first, second) => [first, second].map(({cycles, misses, warps = 32}) => ({cycles, blockCount: 1, warps: Array(warps), caches: {l2: {misses, accesses: 1152}}}));
  const {fix} = units.find(({id}) => id === 'before-and-after'), good = solved(fix), judge = (launches, source = good) => fix.cycles.judge(launches, source), {explain} = fix;
  assert.equal(judge(pair({cycles: 5300, misses: 1152}, {cycles: 4200, misses: 1152})), '');
  assert.match(judge(pair({cycles: 5300, misses: 1152}, {cycles: 2600, misses: 128})), /finds its readings in a cache/);
  assert.match(judge(pair({cycles: 5300, misses: 1152}, {cycles: 5300, misses: 1152})), /more to gain/);
  assert.match(judge(pair({cycles: 5300, misses: 1152}, {cycles: 4200, misses: 1152, warps: 1})), /same blocks and threads/);
  assert.match(judge([]), /^The program has 0 launches/);
  // Several blocks leave less to gain, and one more store is found in the program.
  assert.equal(judge(pair({cycles: 5300, misses: 1152}, {cycles: 4720, misses: 1152})), '');
  assert.match(judge(pair({cycles: 5300, misses: 1152}, {cycles: 4720, misses: 1152}), good.replace('    out[i] = s', '    out[i] += s')), /still adds to/);
  assert.equal(judge(pair({cycles: 5300, misses: 1152}, {cycles: 4200, misses: 1152}), good.replace('before[1, n](a, old)\na = cuda.to_device(v)\nafter[1, n](a, new)', 'for f, o in ((before, old), (after, new)):\n    a = cuda.to_device(v)\n    f[1, n](a, o)')), '');
  // The two launches in the other order, and a kernel before that was changed.
  const swapped = good.replace('before[1, n](a, old)', 'X').replace('after[1, n](a, new)', 'before[1, n](a, old)').replace('X', 'after[1, n](a, new)');
  assert.equal(judge(pair({cycles: 4200, misses: 1152}, {cycles: 5300, misses: 1152}), swapped), '');
  assert.match(judge(pair({cycles: 5300, misses: 1152}, {cycles: 5300, misses: 1152}), swapped), /more to gain/);
  const change = good.replace('def before(a, out):\n', 'def before(a, out):\n    out[i] = 1\n');
  assert.notEqual(change, good);
  assert.match(judge(pair({cycles: 5300, misses: 1152}, {cycles: 4200, misses: 1152}), change), /not the given one/);
  assert.equal(judge(pair({cycles: 5300, misses: 1152}, {cycles: 4200, misses: 1152}), good.replace('def before(a, out):', 'def before(a, out):  # old')), '');
  assert.match(explain([256, 256]), /still compares with 32 sensors/);
  assert.match(explain([8192, 1024]), /do not give the same/);
  const same = units.find(({id}) => id === 'the-same-start').fix.cycles.judge, launch = memory => ({warps: [{memory}, {memory}]});
  assert.equal(same([launch(500), launch(490)]), '');
  assert.match(same([launch(500), launch(265)]), /still finds its numbers in the cache/);
  assert.match(same([launch(500)]), /starts 1 launch\./);
});
test('a comparison names each launch after its kernel, also when the learner changes their order', async () => {
  const {cyclesHtml} = await import('../src/cycles.mjs'), {fix} = units.find(({id}) => id === 'before-and-after');
  const names = source => [...cyclesHtml(fix.cycles, [launchOf(500), launchOf(400)], source).matchAll(/class="t">(\w+)</g)].map(([, name]) => name);
  assert.deepEqual(names(solved(fix)), ['before', 'after']);
  const swapped = solved(fix).replace('before[1, n](a, old)', 'X').replace('after[1, n](a, new)', 'before[1, n](a, old)').replace('X', 'after[1, n](a, new)');
  assert.deepEqual(names(swapped), ['after', 'before']);
});
test('the names of launches: one after the other, in one loop, and none when the program is not that plain', async () => {
  const {kernelsOf} = await import('../content/cycles.mjs'), {cyclesHtml} = await import('../src/cycles.mjs');
  const {program, cycles} = units.find(({id}) => id === 'the-size-of-the-job');
  assert.deepEqual(kernelsOf(program, 4), ['rows', 'cols', 'rows', 'cols']);
  assert.deepEqual(kernelsOf(program, 3), []);
  assert.deepEqual(kernelsOf(program.replace('    rows[1, n](a, out)\n    cols', '    rows[1, n](a, out); cols'), 4), []);
  assert.deepEqual(kernelsOf(program.replace('rows[1, n]', 'f[1, n]'), 4), []);
  assert.deepEqual(kernelsOf(program.replace('rows[1, n]', 'rows[\n        1, n]'), 4), []);
  assert.deepEqual(kernelsOf(program.replace('    rows[1, n]', '    if n > 32:\n        rows[1, n]'), 4), []);
  const swapped = program.replace('rows[1, n](a, out)', 'X').replace('cols[1, n](b, out)', 'rows[1, n](a, out)').replace('X', 'cols[1, n](b, out)');
  assert.deepEqual(kernelsOf(swapped, 4), ['cols', 'rows', 'cols', 'rows']);
  const four = [1, 2, 3, 4].map(n => launchOf(n * 100));
  assert.match(cyclesHtml(cycles, four, program), /1,024 sensors/);
  const changed = cyclesHtml(cycles, four, program.replace('1024', '256'), program);
  assert.doesNotMatch(changed, /1,024 sensors/);
  assert.match(changed, /Launches 3 and 4/);
});
test('a goal or a hint that names a line means a line with code, and a goal names a line that the answer changes', () => {
  for (const {key, fix} of units) {
    const lines = fix.program.split('\n'), changed = answerTo(fix).flatMap(([first, , last]) => Array.from({length: last - first + 1}, (_, i) => first + i));
    const said = [fix.goal, ...fix.hints ?? [], ...Array.isArray(fix.cycles?.hints) ? fix.cycles.hints : []].join(' ').replace(/<[^>]+>/g, '');
    for (const [, from, to] of said.matchAll(/\b[Ll]ines? (\d+)(?:(?: to | and )(\d+))?/g)) for (const n of [from, to].filter(Boolean)) assert.ok(lines[n - 1]?.trim(), `${key}: line ${n} is empty`);
    for (const [, from] of fix.goal.matchAll(/\b(?:[Cc]hange|[Rr]eplace) lines? (\d+)/g)) assert.ok(changed.includes(Number(from)), `${key}: the answer does not change line ${from}`);
  }
});

test('chapter 16: the program to mend and its solution are not refused, and an added line or an if is', () => {
  const lessons = COURSE.chapters.find(({folder}) => folder === 'keep-and-reuse').lessons, by = id => lessons.find(unit => unit.id === id).fix;
  for (const {id, fix} of lessons) {
    assert.equal(fix.refuse(fix.program), '', id);
    assert.equal(fix.refuse(solved(fix)), '', id);
  }
  const prompt = by('prompt-first');
  for (const n of [2, 3, 4]) assert.equal(prompt.refuse(prompt.program.replace('keep[1, 1](x, k, 0)', `keep[1, ${n}](x, k, 0)`)), '', n);
  assert.match(prompt.refuse(prompt.program.replace('keep[1, 1](x, k, 0)', 'keep[1, 7](x, k, 0)')), /larger launch/);
  assert.match(prompt.refuse(prompt.program.replace('keep[1, 1](x, k, 0)\n', 'keep[1, 1](x, k, 0)\nkeep[1, 5](x, k, 0)\n')), /Change only/);
  const keys = by('same-keys');
  assert.match(keys.refuse(keys.program.replace('    keys[1, n + 1]', '    if n == 3: keys[1, n + 1]')), /without an/);
});

test('chapter 16: a launch not in whole numbers is refused, and an old line kept as a comment is not', () => {
  const lessons = COURSE.chapters.find(({folder}) => folder === 'keep-and-reuse').lessons, by = id => lessons.find(unit => unit.id === id).fix;
  const prompt = by('prompt-first'), keys = by('same-keys'), bits = by('eight-bits');
  assert.match(prompt.refuse(prompt.program.replace('keep[1, 1](x, k, 0)', 'keep[1, len(text)](x, k, 0)')), /two whole numbers/);
  assert.equal(keys.refuse(keys.program.replace('    keys[1, n + 1](x, k, 0, made)', '    # keys[1, n + 1](x, k, 0, made)\n    keys[1, 1](x, k, n, made)')), '');
  assert.equal(bits.refuse(bits.program.replace('s = 0.01', '# s = 0.01\ns = 0.02')), '');
  assert.doesNotMatch(bits.refuse(bits.program.replace('print(', 'print(1, ')), /np\.int8/);
});

test('chapter 16: a spaced launch, a typo, a comment with if, and a launch that does not begin at n', () => {
  const lessons = COURSE.chapters.find(({folder}) => folder === 'keep-and-reuse').lessons, by = id => lessons.find(unit => unit.id === id).fix;
  const prompt = by('prompt-first'), keys = by('same-keys'), swap = (fix, line) => fix.program.replace(/^keep\[1, 1\]\(x, k, 0\)$/m, line);
  for (const line of ['keep[1, 7] (x, k, 0)', 'keep [1, 7](x, k, 0)']) assert.match(prompt.refuse(swap(prompt, line)), /larger launch/, line);
  for (const line of ['keep[1, 5(x, k, 0)', 'keep[1, 5](x, k, 0', 'keep[1,5](x, k, 0)', 'keep[5, 1](x, k, 0)']) assert.equal(prompt.refuse(swap(prompt, line)), '', line);
  const loop = line => keys.program.replace('    keys[1, n + 1](x, k, 0, made)', line);
  assert.equal(keys.refuse(loop('    # start one thread if the word is new\n    keys[1, 1](x, k, n, made)')), '');
  assert.match(keys.refuse(loop('    keys[1, 1](x, k, 3 - n, made)')), /third number/);
  assert.equal(keys.refuse(loop('    keys[1, 1](x, k, 0, made)')), '');
});

test('chapter 17: the program to mend and its solution are not refused', () => {
  for (const {id, fix} of COURSE.chapters.find(({folder}) => folder === 'again-and-again').lessons) {
    assert.equal(fix.refuse(fix.program), '', id);
    assert.equal(fix.refuse(solved(fix)), '', id);
  }
});

test('the next characters: each answer passes its refusal, and the arrays that pick reads are on the GPU, in one byte in step 5', () => {
  const {steps} = COURSE.projects.find(({id}) => id === 'next-characters'), [, two, , four, five] = steps;
  for (const step of steps) assert.equal(step.refuse?.(step.answer) ?? '', '', step.id);
  assert.equal(two.refuse(two.answer.replace('probs[1, 9]', 'probs[9, 1]')), '');
  assert.match(four.refuse(four.answer.replace('pick[1, 1](p, rs[n], n, ks)', 'pick[1, 1](q, rs[n], n, ks)')), /not on the GPU/);
  assert.match(four.refuse(four.answer.replace('ks = cuda.to_device(g)', 'ks = g')), /Keep <code>ks<\/code> on the GPU/);
  assert.match(five.refuse(five.answer.replace('pick[1, 1](c8, rs[n], n, ks)', 'pick[1, 1](c, rs[n], n, ks)')), /one byte/);
  assert.equal(five.refuse(five.answer.replace('np.array(h, np.int8)', 'np.array(h, np.uint8)')), '');
  assert.equal(four.explain([7, ...Array(13).fill(7)]).startsWith('Every character is t.'), true);
});

test('the next characters: a one-line copy into bytes, ks set twice, and an argument that is not a name are not refused', () => {
  const {steps} = COURSE.projects.find(({id}) => id === 'next-characters'), [, , three, four, five] = steps;
  assert.equal(five.refuse(five.answer.replace('b = np.array(h, np.int8)\nc8 = cuda.to_device(b)', 'c8 = cuda.to_device(np.array(h, np.int8))')), '');
  assert.equal(five.refuse(five.answer.replace('b = np.array(h, np.int8)\nc8 = cuda.to_device(b)', 'h = np.array(h, np.int8)\nc8 = cuda.to_device(h)')), '');
  const kept = four.answer.replace('g = np.zeros(14, np.int64)', `q = p.copy_to_host()\n${three.answer.slice(three.answer.indexOf('k = chars.index'), three.answer.indexOf('out = ""'))}g = np.zeros(14, np.int64)`);
  assert.match(kept, /ks = \[k\][^]*ks = cuda\.to_device/);
  assert.equal(four.refuse(kept), '');
  assert.equal(five.refuse(five.answer.replace('pick[1, 1](c8, rs[n], n, ks)', 'pick[1, 1](cuda.to_device(b), rs[n], n, ks)')), '');
});

test('the next characters: probabilities of whole numbers get a hint about the type of p and the division', () => {
  const two = COURSE.projects.find(({id}) => id === 'next-characters').steps[1];
  assert.match(two.explain(Array.from({length: 81}, (_, i) => i % 9 === 0 ? 100 : 0)), /np\.zeros\(81\)/);
});

test('the next characters: every line of every program of the project fits 35 characters', () => {
  for (const {id, program, answer} of COURSE.projects.find(({id}) => id === 'next-characters').steps)
    for (const line of `${program}\n${answer}`.split('\n')) assert.ok(line.length <= 35, `${id}: ${line}`);
});

test('a store outside of shared memory is found before the program runs, and only when it is sure', async () => {
  const {early} = await import('../src/check.mjs');
  // No program of the course is stopped.
  for (const {key, program = '', fix} of units) for (const source of [program, fix.program, solved(fix)]) assert.equal(early(source), null, key);
  for (const {key, steps} of COURSE.projects) for (const {program, answer} of steps) for (const source of [program, answer]) assert.equal(early(source), null, key);
  const good = id => solved(units.find(unit => unit.id === id).fix), room = good('room-for-a-block'), row = good('turn-each-row');
  const wide = early(room.replace('turn[16, 64]', 'turn[1, 1024]'));
  assert.equal(wide.pass, false);
  assert.match(wide.text, /^A block has 1024 threads, and <code>s<\/code> has 64 places\./);
  assert.match(early(row.replace('turn[16, 32]', 'turn[1, 512]')).text, /has 512 threads, and <code>s<\/code> has 32 places/);
  assert.match(early(row.replace('turn[16, 32]', 'turn[1, 16 * 32]')).text, /has 512 threads/);
  // Not sure: a size or a number of threads with a name, a store behind an if, or another place than the thread's own.
  for (const source of [row.replace('turn[16, 32]', 'turn[1, n]'), row.replace('32, np.int64', 'SIZE, np.int64'), row.replace('turn[16, 32]', 'turn[1, 512]').replace('    s[t] = a[i]', '    if t < 32:\n        s[t] = a[i]'),
    row.replace('turn[16, 32]', 'turn[1, 512]').replace('s[t] = a[i]', 's[t % 32] = a[i]'), row.replace('turn[16, 32]', '# turn[1, 512]'),
    // The number of the thread changes before the store, and an old launch stands between triple quotes.
    ...['t = t % 32', 't %= 32', 't //= 16', 't, q = i % 32, 0', 'q, t = 0, i % 32'].map(line => row.replace('turn[16, 32]', 'turn[1, 512]').replace('    s[t] = a[i]', `    ${line}\n    s[t] = a[i]`)),
    row.replace('turn[16, 32](a, at, out)', "'''\nturn[1, 512](a, at, out)\n'''\nturn[16, 32](a, at, out)")]) assert.equal(early(source), null, source);
  // Reading the number, or comparing it, is no new value.
  assert.ok(early(row.replace('turn[16, 32]', 'turn[1, 512]').replace('    s[t] = a[i]', '    if t == 0:\n        out[0] = t\n    s[t] = a[i]')));
});
test('a goal in time: met, missed, met by changing the model, and met by dropping what the goal keeps', async () => {
  const unit = units.find(u => u.id === 'pinned'), {fix} = unit, good = solved(fix), {MODEL} = await import('../content/timeline.mjs');
  const copy = (direction, start) => ({kind: 'copy', direction, bytes: 131072, start, end: start + 5});
  const ops = [...[0, 1, 2, 3].flatMap(i => [copy('in', i * 30), {kind: 'kernel', start: i * 30 + 5, end: i * 30 + 25}, copy('out', i * 30 + 25)])];
  const reply = (totalUs, model = MODEL, kept = ops) => ({output: fix.wanted + '\n', timeline: {totalUs, model, ops: kept}});
  const again = {output: fix.again.wanted + '\n'};
  assert.equal((await check(unit, good, say([reply(150), again]))).pass, true);
  assert.match((await check(unit, good, say([reply(250)]))).text, /takes 250 µs in the model/);
  const changed = await check(unit, good, say([reply(50, {...MODEL, copy_cost_us: 0, kernel_us: 1})]));
  assert.match(changed.text, /changes the model’s <code>copy_cost_us<\/code> and <code>kernel_us<\/code>/);
  const three = await check(unit, good, say([reply(50, {...MODEL, copy_cost_us: 0, kernel_us: 1, disk_gbps: 70})]));
  assert.match(three.text, /<code>copy_cost_us<\/code>, <code>kernel_us<\/code> and <code>disk_gbps<\/code>\./);
  const unsaid = await check(unit, good, say([reply(50, null)]));
  assert.match(unsaid.text, /did not say which numbers its model used/);
  const fewer = await check(unit, good, say([reply(100, MODEL, ops.filter(op => op.kind !== 'copy' || op.start < 30))]));
  assert.match(fewer.text, /asks for 4 copies to the GPU, and this run has 1/);
  const smaller = await check(unit, good, say([reply(100, MODEL, ops.map(op => op.kind === 'copy' ? {...op, bytes: 8} : op))]));
  assert.match(smaller.text, /needs at least 524,288 bytes copied to the GPU, and this run has 32/);
});

test('feeding the GPU from a disk: each answer passes its step, and each shortcut is refused', async () => {
  const {steps} = COURSE.projects.find(({id}) => id === 'feed-from-disk');
  const file = 4 * (1 << 15), {MODEL} = await import('../content/timeline.mjs');
  // The operations of a run, as the runtime reports them: four reads, four launches, and copies.
  const run = ({pieces = 1, pinned = true, direct = false, read = file} = {}) => {
    const ops = [];
    for (let k = 0; k < 4; k++) {
      ops.push({kind: 'read', bytes: read, route: direct ? 'direct' : 'cpu'});
      if (!direct) for (let p = 0; p < pieces; p++) ops.push({kind: 'copy', direction: 'in', bytes: file / pieces, pinned});
      ops.push({kind: 'kernel'}, {kind: 'copy', direction: 'out', bytes: 4, pinned});
    }
    return {timeline: {totalUs: 1, model: MODEL, ops}};
  };
  const [one, two, three, four] = steps, refused = (step, source, reply) => step.timeline.refuse(source, reply);
  assert.equal(refused(one, one.answer, run({pinned: false})), '');
  assert.match(refused(one, one.answer, run({pinned: false, read: file / 2})), /needs at least 524,288 bytes read from the disk/);
  assert.match(refused(one, one.answer, run({pinned: false, direct: true})), /copied to the GPU/);
  assert.equal(refused(two, two.answer, run()), '');
  assert.match(refused(two, two.answer, run({pinned: false})), /pageable memory/);
  // Filling the pinned buffer from a NumPy array skips the step's lesson, though the model does not time it.
  const filled = two.answer.replace(/with open\(name, 'rb'\) as f:\n\s+f\.readinto\(h\)/, 'h[:] = np.fromfile(name, t)');
  assert.notEqual(filled, two.answer);
  assert.match(refused(two, filled, run()), /straight into the pinned buffer/);
  assert.equal(refused(three, three.answer, run()), '');
  assert.equal(refused(four, four.answer, run({direct: true})), '');
  // A missing wait is the runtime's to find (tests/browser.cjs). Here: step 3 still reads straight into the
  // pinned buffers, and step 4 reads every file straight into the GPU.
  assert.match(refused(three, three.answer.replace('f.readinto(b)', 'b[:] = np.fromfile(name, t)'), run()), /straight into the pinned buffer/);
  assert.match(refused(four, four.answer, run({direct: false})), /read_into_gpu/);
  assert.match(refused(four, four.answer, run({direct: true, read: file / 2})), /needs at least 524,288 bytes read from the disk/);
});

test('a loader for a model: each answer passes its step, and each shortcut and missing wait is refused', async () => {
  const {steps} = COURSE.projects.find(({id}) => id === 'batch-loader'), {waitsBeforeWrite} = await import('../content/projects/batch-loader.mjs');
  const {MODEL} = await import('../content/timeline.mjs'), sizes = [65536, 65536, 65536, 53392];
  // The operations of a run, as the runtime reports them: for each batch the CPU's work, a copy in and a launch.
  const run = ({pinned = true, back = 1, batches = sizes, prepared = batches} = {}) => {
    const ops = [];
    // The total starts as one number copied from a NumPy array.
    ops.push({kind: 'copy', direction: 'in', bytes: 4, pinned: false});
    batches.forEach((size, k) => ops.push({kind: 'cpu', bytes: 4 * prepared[k]}, {kind: 'copy', direction: 'in', bytes: 4 * size, pinned}, {kind: 'kernel'}));
    for (let k = 0; k < back; k++) ops.push({kind: 'copy', direction: 'out', bytes: 4, pinned: false});
    return {timeline: {totalUs: 1, model: MODEL, ops}};
  };
  const [one, two, three, four] = steps, refused = (step, source, reply) => step.timeline.refuse(source, reply);
  assert.equal(refused(one, one.answer, run({pinned: false, back: 4})), '');
  assert.match(refused(one, one.answer, run({pinned: false, batches: [131072, 118928]})), /asks for 4 launches, and this run has 2/);
  assert.match(refused(one, one.answer, run({pinned: false, prepared: [65536, 65536, 65536, 0]})), /needs at least 1,000,000 bytes of CPU work/);
  assert.equal(refused(two, two.answer, run({pinned: false})), '');
  assert.match(refused(two, two.answer, run({pinned: false, back: 4})), /asks for 1 copy from the GPU, and this run has 4/);
  assert.equal(refused(three, three.answer, run()), '');
  assert.match(refused(three, three.answer, run({pinned: false})), /pageable memory/);
  assert.equal(refused(four, four.answer, run()), '');
  // The runtime does not see the CPU write into pinned memory while a copy may still read it: the page looks for the wait.
  const unwaited = four.answer.replace('    s.synchronize()\n', '');
  assert.notEqual(unwaited, four.answer);
  assert.match(refused(four, unwaited, run()), /wait for its stream/);
  // The wait comes before the write. With none before it, a write by copyto, to a renamed buffer or in a renamed loop is found too.
  assert.match(waitsBeforeWrite(four.answer.replace('    s.synchronize()\n    h[j][:c] = x[k:k + c]', '    h[j][:c] = x[k:k + c]\n    s.synchronize()')), /wait for its stream/);
  assert.match(waitsBeforeWrite(unwaited.replace(/\bh\b/g, 'buf')), /wait for its stream/);
  assert.match(waitsBeforeWrite(unwaited.replace('h[j][:c] = x[k:k + c]', 'np.copyto(h[j][:c], x[k:k + c])')), /wait for its stream/);
  assert.match(waitsBeforeWrite(unwaited.replace(/\bk\b/g, 'i')), /wait for its stream/);
  assert.equal(waitsBeforeWrite(four.answer.replace('    s.synchronize()', '    ss[j].synchronize()  # wait')), '');
  // A program that does not write into a buffer h is not judged by this check.
  assert.equal(waitsBeforeWrite(steps[0].answer), '');
});
test('managed memory: a print after a launch with no wait is refused, also in the next round of a loop', async () => {
  const {unwaited} = await import('../content/managed-memory/waits.mjs');
  const chapter = COURSE.chapters.find(({folder}) => folder === 'managed-memory');
  for (const unit of chapter.units) {
    assert.equal(unwaited(solved(unit.fix)), '', unit.key);
    if (!unit.isTask) assert.equal(unwaited(unit.program), '', unit.key);
  }
  const task = chapter.units.find(({isTask}) => isTask), given = task.fix.program;
  // The wait taken out of the loop, but the print kept in it.
  assert.match(unwaited(given.replace('    cuda.synchronize()\n', '')), /^Line 19 prints on the CPU while a kernel may still use/);
  // No wait at all before the last print.
  assert.match(unwaited(solved(task.fix).replace('cuda.synchronize()\n', '')), /^Line 20 prints/);
  // A print before the launch, in a loop with no wait: the next round reads what the last launch may still use.
  assert.match(unwaited(given.replace('    update[128, 256](w, g)\n    cuda.synchronize()\n    print(k, w[0])', '    print(k, w[0])\n    update[128, 256](w, g)\ncuda.synchronize()')), /^Line 18 prints/);
  // A wait in a comment is no wait, and a copy back to the CPU waits.
  assert.match(unwaited('work[1, 4](m)\n# cuda.synchronize()\nprint(m)\n'), /^Line 3 prints/);
  assert.equal(unwaited('twice[256, 256](x, y)\nprint(y.copy_to_host()[:3])\n'), '');
  assert.match(unwaited('for k in range(4):  # steps\n    print(m)\n    work[1, 4](m)\n'), /^Line 2 prints/);
  // Only a print that names a managed array counts, when the program makes one.
  const made = 'm = cuda.managed_array(4, np.float32)\nwork[1, 4](m)\n';
  assert.equal(unwaited(made + 'print(k)\ncuda.synchronize()\nprint(m)\n'), '');
  assert.match(unwaited(made + 'print(m[:2])\n'), /^Line 3 prints/);
  // A write alone is a use, and a launch over two lines is no use.
  assert.match(unwaited(made + 'm[:] = 2\n'), /^Line 3 uses/);
  assert.equal(unwaited('m = cuda.managed_array(4, np.float32)\nwork[1, 4](\n    m, m)\ncuda.synchronize()\nprint(m)\n'), '');
  // The refusals of the lessons: a copy, an ordinary array, and a missing wait.
  const one = chapter.units.find(({id}) => id === 'one-array');
  // The given program waits too late: the CPU reads m on line 15 while the first kernel may still run.
  assert.match(one.fix.refuse(one.fix.program), /^Line 15 uses the managed array on the CPU/);
  assert.equal(one.fix.refuse(solved(one.fix)), '');
  assert.match(one.fix.refuse(solved(one.fix).replace('m = cuda.managed_array(', 'm = np.zeros(')), /should stay a managed array/);
  assert.match(one.fix.refuse(solved(one.fix).replace('m[:] = 2\n', 'm[:] = 2\nd = cuda.to_device(m)\n')), /needs no copy/);
  // A write too early is found as well as a read, and a print at the end without its wait.
  assert.match(one.fix.refuse(solved(one.fix).replace('cuda.synchronize()\ns = m[:3].sum()\nm[:] = 2', 's = m[:3].sum()\ncuda.synchronize()\nm[:] = 2')), /^Line 15 uses/);
  assert.match(one.fix.refuse(solved(one.fix).replace(/cuda\.synchronize\(\)\nprint/, 'print')), /^Line 19 prints/);
});

test('a managed array that finds no room after many runs gets it after one fresh start, and other errors are left as they are', async () => {
  const {machine} = await import('../src/machine.mjs');
  const room = 'Traceback (most recent call last):\n  File "program.py", line 11, in <module>\nCudaAPIError: [2] Call to cuMemAllocManaged results in CUDA_ERROR_OUT_OF_MEMORY\n';
  const runWith = async (errors, memory = 9e8) => {
    const calls = [];
    const frame = {onEvent: () => () => {}, call: async name => {
      calls.push(name);
      if (name !== 'run') return {};
      const error = errors.shift();
      return error ? {programError: true, error, memory} : {stdout: '[3.]\n'};
    }};
    const {outcome} = await machine(async () => frame, {ready: async () => undefined}).exec({task: ask => ask('m = cuda.managed_array(4, np.float32)\n')}, {stage: () => {}, crash: () => {}});
    return {outcome, calls: calls.join(' ')};
  };
  const once = await runWith([room]);
  assert.deepEqual([once.outcome.output, once.outcome.error, once.calls], ['[3.]\n', '', 'start run stop start run']);
  // Only once: a second failure is the program's answer, as the runtime gave it.
  const twice = await runWith([room, room]);
  assert.deepEqual([twice.outcome.error, twice.calls], [room, 'start run stop start run']);
  // In a tab with little memory used, the program itself asked for too much: no fresh start.
  const small = await runWith([room], 1e8);
  assert.deepEqual([small.outcome.error, small.calls], [room, 'start run']);
  const other = await runWith(['NameError: x\n']);
  assert.deepEqual([other.outcome.error, other.calls], ['NameError: x\n', 'start run']);
});
// CDG-203: step 3 of these lessons draws the learner's own run. Before a run it has only words, which
// reason from the numbers the model declares; what a run measured comes from `ran`.
test('step 3 of a picture of the learner\'s run stores no run, and its comparisons are changes to the example', async () => {
  const {changed, runOf} = await import('../content/timeline.mjs'), live = lessons.filter(lesson => lesson.map?.live);
  assert.ok(live.length >= 3);
  for (const lesson of live) {
    assert.ok(lesson.timeline, `${lesson.key}: a picture of a run needs the run's timeline`);
    for (const place of lesson.places) {
      assert.doesNotMatch(place.say, /in your run/i, `${lesson.key}: the words before a run`);
      if (place.until !== undefined) assert.equal(typeof place.until, 'function', `${lesson.key}: a time of the run comes from the run`);
      if (place.data) assert.ok(lesson.map.compare?.[place.data], `${lesson.key}: ${place.data}`);
    }
    for (const [name, {change, about}] of Object.entries(lesson.map.compare ?? {})) {
      assert.notEqual(changed(lesson.program, change), lesson.program, `${lesson.key}: ${name}`);
      assert.match(about, /^with /, `${lesson.key}: ${name}`);
    }
  }
  assert.throws(() => changed('a = 1', [['b', 'c']]), /has no "b"/);
  // The run as step 3 gets it.
  const run = runOf({output: '7\n', timeline: {totalUs: 30, ops: [{kind: 'copy', direction: 'in', startUs: 0, endUs: 10, stream: 0, cpuUs: [0, 2]}, {kind: 'kernel', startUs: 10, endUs: 30, stream: 0}]}});
  assert.deepEqual(run, {output: '7\n', total: 30, rows: {cpu: [[0, 2, 'copy']], disk: [], in: [[0, 10, 'copy', 0]], out: [], sm: [[10, 30, 'kernel', 0]]}, vary: null, compare: {}});
  // The chapter "Where does the time go?" keeps no stored run.
  assert.throws(() => readFileSync(new URL('../content/where-the-time-goes/runs.mjs', import.meta.url)));
});

test('chapter 2: the task refuses an if for the kind of an hour, and takes the test of i in its usual forms', () => {
  const fix = units.find(item => item.id === 'warm-hours').fix, answer = solved(fix);
  const swap = (from, to) => { assert.ok(answer.includes(from), from); return answer.replace(from, to); };
  assert.ok(fix.refuse(fix.program), 'the given program');
  assert.equal(fix.refuse(answer), '', 'the answer');
  for (const test of ['if i < len(temps):', 'if (i < temps.size):', 'if temps.size > i:', 'if i < temps.shape[0]:']) assert.equal(fix.refuse(swap('if i < temps.size:', test)), '', test);
  assert.equal(fix.refuse(swap('if i < temps.size:', 'if i >= temps.size: return\n    if i < temps.size:')), '', 'an early return');
  assert.equal(fix.refuse(answer.replace('print(', 'print("if", ')), '', 'a string on the CPU');
  assert.equal(fix.refuse(swap('k = min(k, 2)', 'k = (t >= 10) + (t >= 20)')), '', 'comparisons added up');
  assert.ok(fix.refuse(swap('k = min(k, 2)', 'k = 0 if t < 10 else 1')), 'an if inside a line');
  assert.ok(fix.refuse(swap('if i < temps.size:', 'if i < temps.size and temps[i] >= 20:')), 'a test of i with more after it');
});
