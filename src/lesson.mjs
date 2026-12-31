// SPDX-License-Identifier: MIT
// One lesson, or one program to write: the guess, the program and its Output, what happened, the
// program to mend, and the learner's work. steps.mjs shows a lesson as four steps, and map.mjs
// draws the GPU. Without a runtime the page stays as it is: text, all open.
//
// mountLesson(article) gives back what ends the lesson, because the next one comes in the same
// window (app.mjs).
import {unitOf} from '../content/course.mjs';
import {TRIES, answerTo, friendly, missed} from './answer.mjs';
import {check, early} from './check.mjs';
import {countsHtml} from './counts.mjs';
import {cyclesHtml} from './cycles.mjs';
import {timelineHtml} from './timeline.mjs';
import {changed, runOf} from '../content/timeline.mjs';
import {mountChapterEnd} from './shell/chapter-end.mjs';
import {FILE, leave, warmUp, work as onGPU} from './machine.mjs';
import {mountWalk} from './map.mjs';
import {numbersIn, pixels} from './picture.mjs';
import {forget, key, read, write} from './records.mjs';
import {mountSteps, placeOf} from './steps.mjs';

const FIELDS = {example: 'string', fix: 'string', choice: 'string', tried: 'string', answered: 'boolean', done: 'boolean', shown: 'boolean', walked: 'boolean', misses: 'number'};
const same = (a, b) => a.trimEnd() === b.trimEnd();
const make = (tag, props = {}) => Object.assign(document.createElement(tag), props);

export function mountLesson(article, {canRun}) {
  const unit = unitOf(article.dataset.lesson), {fix, isTask} = unit, isLesson = !isTask, id = unit.key;
  const $ = name => article.querySelector(`[data-${name}]`);
  const ends = [], listen = (target, type, act) => { target.addEventListener(type, act); ends.push(() => target.removeEventListener(type, act)); };
  const walk = isLesson ? mountWalk($('map-box'), unit, article.querySelector('[data-step=why]'), {canRun}) : null;
  // The last page of a chapter asks what was unclear and, once every part is done, for a star.
  const end = article.dataset.parts ? mountChapterEnd({appId: 'gpu-python-lab', repository: 'https://github.com/snowch-labs/gpu-python-lab',
    chapter: document.querySelector('#place a').textContent, after: article,
    finished: () => article.dataset.parts.split(' ').every(part => read(part).done === true)}) : null;
  if (!canRun) return () => ends.forEach(end => end());

  const ui = {code: $('code'), numbers: $('numbers'), run: $('run'), stop: $('stop'), status: $('status'), bar: $('bar'), output: $('output'), hint: $('fix-feedback'), done: $('done'), reset: $('reset'), storage: $('storage'), compare: $('compare'), counts: article.querySelector('[data-counts]')};
  const given = {example: isLesson ? unit.program : '', fix: fix.program};
  const fresh = () => ({mode: isLesson ? 'example' : 'fix', choice: '', answered: false, done: false, misses: 0, tried: undefined, shown: false, walked: false, example: undefined, fix: undefined});
  // The learner's work in a stored record. Its other fields are the place among the steps.
  const workIn = stored => Object.fromEntries(Object.entries(FIELDS).map(([name, type]) => [name, typeof stored[name] === type ? stored[name] : fresh()[name]]));
  const saved = read(id), record = {...fresh(), ...workIn(saved)};
  // The work as it was stored when this page last saw it.
  let known = workIn(saved), stored = Object.keys(saved).length > 0, steps = null, busy = false, over = false;
  const client = {};
  // What the last run of each program left: {ran, output, error, line, status, missed, refused}.
  const results = {example: {}, fix: {}};
  // The runs of the changed copies that step 3 compares with the learner's run. They run once on this page.
  let compared = null;
  const work = mode => record.mode === mode ? ui.code.value : record[mode] ?? given[mode];
  const fixing = () => record.mode === 'fix', result = () => results[record.mode];
  const asGiven = () => !fixing() && same(ui.code.value, given.example);
  // Something that a learner would miss. A look around the steps is not work.
  const worthKeeping = () => Boolean(record.choice) || record.answered || record.done || record.misses > 0 || ['example', 'fix'].some(mode => !same(work(mode), given[mode]));

  // The editor: line numbers, the lines to read before the first run, the line of an error, and the
  // lines that the picture is at. All three grow with the text, because a phone can make it larger:
  // a mark stands on line breaks, and the program is as high as the line numbers beside it.
  const marks = [];
  ui.code.rows = 1;
  function mark(from, to, kind) {
    const node = make('div', {className: 'marks', ariaHidden: 'true'});
    node.append('\n'.repeat(from - 1), make('div', {className: 'marker ' + kind, textContent: '\n'.repeat(to - from + 1)}));
    ui.numbers.before(node);
    marks.push(node);
  }
  function drawEditor() {
    const now = result(), lines = ui.code.value.split('\n'), last = lines.at(-1) === '' && lines.length > 1;
    // The end of the text is a line of its own, without a number.
    ui.numbers.textContent = lines.slice(0, last ? -1 : undefined).map((_, i) => i + 1).join('\n') + (last ? '\n\n' : '');
    ui.numbers.style.paddingBottom = ui.code.scrollWidth > ui.code.clientWidth ? '16px' : '';
    marks.splice(0).forEach(node => node.remove());
    if (now.line && now.ran === ui.code.value) mark(now.line, now.line, 'is-error');
    else if (tracing()) mark(walk.now.from, walk.now.to, 'is-next');
    else if (asGiven() && now.ran === undefined && !record.answered) for (const [from, to] of unit.look) mark(from, to, 'is-look');
    article.classList.toggle('is-tracing', tracing());
  }
  // Beside the steps the program is in view, so the picture marks its lines there. A lesson whose
  // threads stand in lanes beside the code keeps its own code, because the lanes are part of the picture.
  const tracing = () => isLesson && !unit.map?.lanes && steps?.current === 'why' && record.answered && asGiven() && Boolean(article.querySelector('.is-wide'));

  // Takes in what another tab has stored since. Where both changed the same thing, this page's change stays.
  function join() {
    const theirs = workIn(read(id)), {mode} = record;
    record[mode] = ui.code.value;
    let news = false;
    for (const name of Object.keys(theirs)) {
      if (theirs[name] === known[name] || record[name] !== known[name] && !(known[name] === undefined && same(record[name] ?? given[name], given[name]))) continue;
      if (name === mode && busy) continue;
      record[name] = theirs[name];
      news = true;
    }
    known = theirs;
    const source = record[mode] ?? given[mode];
    if (news && source !== ui.code.value) load(source);
    return news;
  }
  function save(told = false) {
    if (over) return;
    const news = join();
    if (!worthKeeping() && !Object.keys(read(id)).length) return;
    const kept = write(id, {...record, ...steps?.record()});
    if (kept) { known = workIn(read(id)); stored = true; }
    if (news) { draw(); steps?.render(); }
    ui.storage.classList.toggle('is-problem', !kept);
    if (!kept) ui.storage.textContent = 'This browser does not keep your changes. Copy your program before you leave.';
    else if (told) ui.storage.textContent = 'Your changes are kept in this browser.';
  }
  const tell = (text, percent = null) => {
    ui.status.textContent = text;
    ui.bar.hidden = percent === null;
    if (percent !== null) ui.bar.value = percent;
  };
  // A program comes into the editor. The hint about the last one goes.
  function load(source) { ui.code.value = source; hideHint(); drawEditor(); }
  function hideHint() { ui.hint.hidden = redo.parentNode.hidden = true; if (ui.compare) ui.compare.hidden = true; }
  function showResult() {
    const {output, status = '', ran} = result();
    ui.output.textContent = output ?? '';
    ui.output.classList.toggle('has-output', Boolean(output));
    ui.output.classList.toggle('is-stale', ran !== undefined && ran !== ui.code.value);
    // The counts belong to the program that made them: the program to mend brings its own, or none.
    if (ui.counts) {
      const {countsHtml: html = ''} = result();
      ui.counts.querySelector('[data-counts-body]').innerHTML = html;
      ui.counts.hidden = !html;
    }
    if (!busy) tell(status);
  }

  function draw() {
    const mended = fixing(), wrong = !ui.hint.hidden && ui.hint.classList.contains('is-wrong');
    // Show the answer: after some wrong tries, and under the hint.
    answer.lines.hidden = !mended || !record.shown;
    answer.ask.parentNode.hidden = !mended || record.shown || record.misses < TRIES || record.done && !wrong;
    // Reset can bring back the bar over the program. The line in work keeps its place on the screen.
    const working = document.activeElement === ui.code, top = working && ui.code.getBoundingClientRect().top;
    ui.reset.hidden = same(ui.code.value, given[record.mode]);
    if (working) scrollBy({top: ui.code.getBoundingClientRect().top - top, behavior: 'instant'});
    ui.reset.textContent = mended ? 'Reset this program' : 'Reset example';
    ui.done.hidden = !record.done;
    end?.show();
    // The first try has no hint yet, so the page only says where to look things up.
    if (isLesson) $('look-up').hidden = !mended || record.done || record.misses > 0 || !ui.hint.hidden;
    ui.run.textContent = mended ? 'Run and check' : 'Run';
    ui.run.disabled = busy;
    ui.stop.hidden = !busy;
    drawEditor();
    if (!isLesson) return;
    for (const input of $('choices').querySelectorAll('input')) input.checked = input.value === record.choice;
    const feedback = $('guess-feedback');
    feedback.innerHTML = unit.why[record.choice] ?? unit.why[''];
    feedback.classList.toggle('is-wrong', Boolean(record.choice) && record.choice !== unit.right);
    for (const node of [feedback, $('explain'), ...article.querySelectorAll('[data-ask]')]) node.hidden = !record.answered;
  }
  const announce = text => { if (isLesson) $('announce').textContent = text; };
  // The example or the program to mend comes into the editor, with its last results.
  function bring(mode) {
    if (record.mode === mode) return;
    record[record.mode] = ui.code.value;
    record.mode = mode;
    ui.code.value = record[mode] ?? given[mode];
    showResult();
    draw();
  }

  async function run() {
    if (busy) return;
    const {mode} = record, source = ui.code.value, now = results[mode] = {ran: source};
    const mending = mode === 'fix';
    busy = true;
    steps ? steps.hold(hideHint) : hideHint();
    tell('');
    ui.output.textContent = '';
    ui.output.classList.remove('has-output', 'is-stale');
    if (ui.counts) ui.counts.hidden = true;
    draw();
    steps?.changed();
    // One mistake can stop the simulated GPU. The page says so and does not run the program: in a hint, or
    // beside the example, which has no hints.
    const stopped = early(source);
    let verdict = mending ? stopped : null, drawn = null;
    if (stopped) Object.assign(now, mending ? {status: 'The program was not run.'} : {status: `The program was not run. ${stopped.text.replace(/<[^>]+>/g, '')}`, missed: true, refused: true});
    else try {
      await onGPU(client, async ask => {
        let reply;
        // The first reply is shown at once. The check may run the program again with other numbers.
        const shown = async text => {
          // The timing model is slow, and it stops for a store outside of an array. The usual run says first what is wrong.
          if (mending ? unit.fix.cycles : unit.cycles) {
            const first = await ask(text);
            if (first.problem || first.late || first.error) { if (!reply) { reply = first; present(now, first, text, mending); } return first; }
          }
          const answer = await ask(text, mending ? {cycles: Boolean(unit.fix.cycles), timeline: Boolean(unit.fix.timeline)} : {counts: Boolean(unit.counts), cycles: Boolean(unit.cycles), timeline: Boolean(unit.timeline)});
          if (!reply) { reply = answer; present(now, answer, text, mending); }
          return answer;
        };
        if (mending) verdict = await check(unit, source, shown, record.misses);
        else {
          reply = await shown(source);
          drawn = await stepThree(reply, source, ask, now);
        }
        return reply.problem ? 'no-compiler' : reply.late ? 'timed-out' : reply.error ? 'program-failed' : 'done';
      }, text => { if (!over) tell(text, /(\d+)%$/.exec(text)?.[1] ?? null); });
    } catch (error) {
      Object.assign(now, {status: error.message, missed: true});
    }
    busy = false;
    if (over) return;
    // Step 3 follows the learner's last run of the example: a run of a changed program, or one that
    // failed, leaves only the words, so that no text says "in your run" about an earlier run.
    if (unit.map?.live && mode === 'example' && !now.refused) walk.live(drawn);
    // A program that stops with a missing wait still ran to its end: its lesson is about that error.
    if (!now.missed && mode === 'example' && (!now.error || now.missingWait) && asGiven()) finished(now);
    if (verdict && !now.missed) judged(verdict, source, now);
    showResult();
    // Saved first: the end of the chapter reads what is saved.
    save();
    draw();
    steps?.changed();
  }
  // Step 3 of a lesson with `map.live` draws the learner's last run of the program as it was given,
  // also one that stopped with a missing wait. A comparison in `map.compare` is a changed copy of that
  // program, {change: [[old, new]], about}: it runs after the learner's run, and the page says so first.
  async function stepThree(reply, source, ask, now) {
    const {timeline, error = '', problem, late} = reply;
    if (!unit.map?.live || !same(source, given.example) || !timeline || timeline.tooLong || problem || late || error && !/MissingWait/.test(error)) return null;
    const run = runOf(reply);
    if (!compared) {
      const found = {};
      for (const [name, {change, about}] of Object.entries(unit.map.compare ?? {})) {
        tell(`Your run is done. Now the page runs the same work ${about}, to draw it beside yours in step 3. That takes about as long as your run.`);
        // A comparison that fails leaves the learner's own run as it was: step 3 says it could not draw it.
        const other = await ask(changed(given.example, change), {timeline: true}).catch(() => ({}));
        if (other.timeline && !other.error && !other.problem && !other.late) found[name] = runOf(other);
      }
      if (Object.keys(found).length === Object.keys(unit.map.compare ?? {}).length) compared = found;
      else now.status += ' The page could not run the changed copy of the program for step 3.';
      run.compare = found;
    } else run.compare = compared;
    return run;
  }
  // What a program printed, and what stopped it.
  function present(now, {output, error, late, problem, counts, cycles, ...timed}, source, mending) {
    const {line, text} = error ? friendly(error, FILE) : {};
    now.line = line;
    now.error = Boolean(error);
    now.missingWait = /MissingWait/.test(error ?? '');
    now.output = output + (error ? `${line ? `Line ${line}: ` : ''}${text}\n` : '');
    now.missed = Boolean(problem || late);
    now.status = problem ?? (late ? 'The program ran for 20 seconds and did not end, so it was stopped. Look for a loop that never ends.' :
      /^MissingWait\b/m.test(error ?? '') ? 'The program ran to its end, but the runtime found a missing wait. Output shows the message.' :
      error ? `The program stopped with an error${line ? ` at line ${line}` : ''}. Output shows the error message.` : 'The program ran to its end.');
    if (over) return;
    ui.output.textContent = now.output;
    ui.output.classList.toggle('has-output', Boolean(now.output));
    // What the simulated GPU counted, below Output.
    if (ui.counts) {
      // A missing wait is an error, and the timeline is still worth seeing.
      const html = now.countsHtml = (error ? '' : countsHtml(unit.counts, counts, source, unit.program) || (mending ? cyclesHtml(unit.fix.cycles, cycles, source) : cyclesHtml(unit.cycles, cycles, source, unit.program)))
        || (error && !/MissingWait/.test(error) ? '' : mending ? timelineHtml(unit.fix.timeline, timed, source) : timelineHtml(unit.timeline, timed, source, unit.program));
      ui.counts.querySelector('[data-counts-body]').innerHTML = html;
      ui.counts.hidden = !html;
    }
  }
  function finished({output}) {
    if (record.answered) return;
    record.answered = true;
    steps.answered('Output: ' + output.trim().split('\n').at(-1).slice(0, 60));
    draw();
    announce(steps.current === 'run' ? $('guess-feedback').textContent : !record.choice ? 'The answer is in step 2.' : `Your guess was ${record.choice === unit.right ? '' : 'not '}right. Step 2 says why.`);
  }
  function judged({pass, head, text}, source, {output, error}) {
    ui.hint.replaceChildren(make('strong', {textContent: head}), ' ', make('span', {innerHTML: text}));
    ui.hint.classList.toggle('is-wrong', !pass);
    ui.hint.hidden = false;
    redo.parentNode.hidden = !pass;
    // A program that was not run has no picture.
    if (ui.compare && output !== undefined) {
      ui.compare.hidden = Boolean(error);
      $('yours').querySelector('svg').outerHTML = pixels(numbersIn(output));
    }
    if (pass) record.done = true;
    else Object.assign(record, missed(record, source, given.fix));
  }

  const button = (words, act, more = '') => {
    const node = make('button', {type: 'button', className: 'lesson-quiet', textContent: words}), line = make('p', {className: 'lesson-again'});
    if (more) node.append(make('span', {className: 'visually-hidden', textContent: more}));
    node.addEventListener('click', act);
    line.append(node);
    return node;
  };
  // The answer after some wrong tries. It leaves the learner's program alone.
  const answer = {box: make('div'), ask: button('Show the answer', () => { record.shown = true; save(); draw(); answer.lines.focus({preventScroll: true}); answer.lines.scrollIntoView({block: 'nearest', behavior: 'instant'}); }), lines: make('section', {className: 'answer', tabIndex: -1})};
  answer.lines.setAttribute('aria-label', 'The answer');
  for (const [number, code, last] of answerTo(fix)) answer.lines.append(make('p', {textContent: last > number ? `In place of lines ${number} to ${last} of the program you were given:` : `Line ${number} of the program you were given should be:`}), make('pre', {className: 'code-block', tabIndex: 0, textContent: code}));
  answer.lines.append(make('p', {innerHTML: fix.pass}));
  answer.box.append(answer.ask.parentNode, answer.lines);
  const redo = button('Try again', () => {
    if (busy) return;
    load(given.fix);
    save(); draw(); showResult();
    steps?.changed();
    steps?.focus();
  }, ' with this program');
  ui.hint.after(answer.box);
  answer.box.after(redo.parentNode);
  redo.parentNode.hidden = true;
  const wait = make('p', {className: 'small'});
  wait.setAttribute('role', 'status');
  const restart = button(`Start this ${isLesson ? 'lesson' : 'task'} again`, () => {
    if (busy) { wait.textContent = 'Wait until the program has ended, or choose Stop. Then start again.'; return; }
    if (worthKeeping() && !confirm(`Start this ${isLesson ? 'lesson' : 'task'} again? This clears ${isLesson ? 'your guess, ' : ''}your program and the done mark. Other lessons stay as they are.`)) return;
    forget(id);
    known = workIn({});
    Object.assign(record, fresh());
    results.example = {}; results.fix = {};
    load(given[record.mode]);
    ui.storage.textContent = wait.textContent = '';
    announce('');
    showResult(); draw();
    walk?.go(0);
    walk?.wait(true);
    steps?.restart(placeOf(null));
    const title = article.querySelector('h1');
    title.tabIndex = -1;
    title.focus({preventScroll: true});
    scrollTo(0, 0);
    steps?.reserve();
  });
  article.append(restart.parentNode, wait);

  const place = placeOf(saved);
  if (isLesson && place.step === 'fix') record.mode = 'fix';
  ui.code.value = record[record.mode] ?? given[record.mode];
  ui.run.addEventListener('click', run);
  ui.stop.addEventListener('click', () => leave(client));
  ui.code.addEventListener('input', () => {
    wait.textContent = '';
    ui.output.classList.toggle('is-stale', result().ran !== undefined && result().ran !== ui.code.value);
    save(true); draw(); steps?.render(); steps?.reserve(0, true);
  });
  ui.reset.addEventListener('click', () => {
    if (busy || !confirm('Put the program back as it was, and lose your changes?')) return;
    load(given[record.mode]);
    save(); draw(); showResult();
    steps?.changed();
    // Not into the editor: a phone would open its keyboard.
    if (steps) steps.focus(); else ui.run.focus();
  });
  // Another tab has saved this lesson. While a program runs here, the next save takes it in.
  listen(window, 'storage', event => {
    if (event.key !== key(id) && event.key !== null || busy || !join()) return;
    draw();
    steps?.changed();
  });
  // Back can show this page as it was. If its stored work was cleared since then, the page starts as new.
  listen(window, 'pageshow', event => { if (event.persisted && stored && !Object.keys(read(id)).length) location.reload(); });
  const size = new ResizeObserver(() => drawEditor());
  size.observe(ui.code.parentElement);

  if (isLesson) {
    // The button in the header has the panel, and gets the focus back when it closes.
    $('open-manuals').addEventListener('click', () => document.getElementById('manuals-open').click());
    $('fix-source').hidden = true;
    const again = () => {
      if (busy || !same(work('example'), given.example) && !confirm('Answer this question again? Your changes to the example will be cleared.')) return;
      bring('example');
      Object.assign(record, {choice: '', answered: false, walked: false});
      walk.go(0);
      walk.wait(true);
      results.example = {};
      load(given.example);
      showResult(); draw();
      steps.ask();
      announce('');
      save();
      $('choices').querySelector('input').focus();
    };
    for (const node of [$('guess-feedback'), $('choices')]) {
      const line = button('Try again', again, ' with this question').parentNode;
      line.dataset.ask = '';
      node.after(line);
    }
    draw();
    $('choices').addEventListener('change', event => { record.choice = event.target.value; save(); draw(); steps.render(); warmUp(given.example); });
    const form = {
      section: $('fix-section'), explain: $('explain'), feedback: $('guess-feedback'), fixFeedback: ui.hint, helped: answer.box, donebar: ui.done, choices: $('choices'), map: $('map-box'),
      announce: $('announce'), redo, fix: {faulty: given.fix}, answer: unit.right, answerText: unit.right,
      opened() { drawEditor(); if (steps?.current === 'run') warmUp(given.example); },
    };
    steps = mountSteps({
      form, article, code: ui.code, reset: ui.reset, storage: ui.storage, status: ui.status, output: ui.output, follow: true, live: false,
      get busy() { return busy; },
      get mode() { return record.mode; },
      get example() { return work('example'); },
      get fix() { return fixing() ? ui.code.value : record.fix ?? null; },
      get marked() { return record.answered; },
      get choice() { return record.choice; },
      get done() { return record.done; },
      get shown() { return result().ran; },
      get failed() { return Boolean(result().error); },
      get refused() { return Boolean(result().refused); },
      get missed() { return ['example', 'fix'].filter(mode => results[mode].missed && !results[mode].refused).map(mode => ({mode}))[0]; },
    }, {bring, moved: () => save()});
    ends.push(() => steps.remove());
    walk.changed = drawEditor;
    // A learner who has been through the lines, or has gone on to the last step, finds everything open.
    $('next=fix').parentNode.classList.add('map-later');
    if (place.step === 'fix' || record.done) record.walked = true;
    walk.wait(!record.walked);
    walk.ended = () => { record.walked = true; save(); announce('The explanation is below the picture.'); };
    steps.start(place);
    drawEditor();
  } else {
    draw();
    warmUp(given.fix);
  }
  article.dataset.ready = '';
  return () => {
    save();
    over = true;
    size.disconnect();
    if (busy) leave(client);
    ends.forEach(end => end());
  };
}
