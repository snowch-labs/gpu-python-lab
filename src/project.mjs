// SPDX-License-Identifier: MIT
// A project at the end of a part: one program that the learner builds in steps. Each step has its own
// goal, hints, outline and check, and begins with the program that passed the step before. The editor
// and the run stand in the step that the learner is at, and go with the learner. Without a runtime
// the page stays as it is: text, all open.
//
// mountProject(article) gives back what ends the page, because the next one comes in the same window (app.mjs).
import {COURSE} from '../content/course.mjs';
import {TRIES, friendly, missed} from './answer.mjs';
import {check, early} from './check.mjs';
import {countsHtml} from './counts.mjs';
import {timelineHtml} from './timeline.mjs';
import {FILE, leave, warmUp, work as onGPU} from './machine.mjs';
import {numbersIn, pixels} from './picture.mjs';
import {forget, key, read, write} from './records.mjs';

const make = (tag, props = {}) => Object.assign(document.createElement(tag), props);
const same = (a, b) => a.trimEnd() === b.trimEnd();

export function mountProject(article, {canRun}) {
  const project = COURSE.projects.find(item => item.key === article.dataset.lesson), {steps} = project, id = project.key, last = steps.length - 1;
  const $ = name => article.querySelector(`[data-${name}]`);
  const items = [...article.querySelectorAll('[data-project-steps]>.step')], titles = items.map(item => item.querySelector('.step-title button')), bodies = items.map(item => item.querySelector('.step-body'));
  const ends = [], listen = (target, type, act) => { target.addEventListener(type, act); ends.push(() => target.removeEventListener(type, act)); };
  const unfold = (i, open) => { bodies[i].hidden = !open; titles[i].setAttribute('aria-expanded', String(open)); };
  for (const [i, button] of titles.entries()) listen(button, 'click', () => unfold(i, bodies[i].hidden));
  if (!canRun) return () => ends.forEach(end => end());

  const ui = {bench: $('project-bench'), code: $('code'), numbers: $('numbers'), run: $('run'), stop: $('stop'), status: $('status'), bar: $('bar'), output: $('output'), hint: $('fix-feedback'),
    reset: $('reset'), storage: $('storage'), compare: $('compare'), counts: $('counts'), next: $('next-step'), done: $('done')};
  const given = steps[0].program;
  // stage: the step that the learner is at. base: the program with which that step began.
  // passed: the program that passed the step, until the learner goes on.
  const FIRST = {source: given, stage: 0, base: given, passed: null, done: false, misses: 0, tried: undefined, shown: false};
  function workIn(stored) {
    const work = {...FIRST};
    for (const name of ['source', 'base', 'passed', 'tried']) if (typeof stored[name] === 'string') work[name] = stored[name];
    for (const name of ['done', 'shown']) if (stored[name] === true) work[name] = true;
    if (Number.isSafeInteger(stored.misses) && stored.misses > 0) work.misses = stored.misses;
    if (Number.isSafeInteger(stored.stage)) work.stage = Math.min(Math.max(stored.stage, 0), last);
    return work;
  }
  const record = workIn(read(id)), client = {};
  let stored = Object.keys(read(id)).length > 0, busy = false, over = false, result = {}, heard = false;
  // How far a record is: another tab may have gone further while a program ran here.
  const far = ({done, stage, passed}) => 100 * done + 2 * stage + (passed !== null);
  const step = () => steps[record.stage];
  const worthKeeping = () => record.stage > 0 || record.done || record.misses > 0 || record.passed !== null || !same(ui.code.value, given);

  function save(told = false) {
    if (over) return;
    record.source = ui.code.value;
    if (!worthKeeping() && !stored) return;
    const kept = write(id, record);
    if (kept) stored = true;
    ui.storage.classList.toggle('is-problem', !kept);
    if (!kept) ui.storage.textContent = 'This browser does not keep your changes. Copy your program before you leave.';
    else if (told) ui.storage.textContent = 'Your changes are kept in this browser.';
  }
  const tell = (text, percent = null) => {
    ui.status.textContent = text;
    ui.bar.hidden = percent === null;
    if (percent !== null) ui.bar.value = percent;
  };
  // Line numbers, and the line of an error, as in a lesson.
  function drawEditor() {
    const lines = ui.code.value.split('\n'), end = lines.at(-1) === '' && lines.length > 1;
    ui.numbers.textContent = lines.slice(0, end ? -1 : undefined).map((_, i) => i + 1).join('\n') + (end ? '\n\n' : '');
    ui.numbers.style.paddingBottom = ui.code.scrollWidth > ui.code.clientWidth ? '16px' : '';
    article.querySelector('.marks')?.remove();
    if (result.line && result.ran === ui.code.value) {
      const node = make('div', {className: 'marks', ariaHidden: 'true'});
      node.append('\n'.repeat(result.line - 1), make('div', {className: 'marker is-error', textContent: '\n'}));
      ui.numbers.before(node);
    }
  }

  // The answer after some wrong tries: the whole program, because each step begins with the learner's own.
  const answer = {box: make('div'), ask: make('button', {type: 'button', className: 'lesson-quiet', textContent: 'Show the answer'}), lines: make('section', {tabIndex: -1})};
  answer.lines.setAttribute('aria-label', 'The answer');
  answer.box.append(make('p', {className: 'lesson-again'}), answer.lines);
  answer.box.firstChild.append(answer.ask);
  ui.hint.after(answer.box);
  listen(answer.ask, 'click', () => {
    record.shown = true; save(); draw();
    answer.lines.focus({preventScroll: true});
    answer.lines.scrollIntoView({block: 'nearest', behavior: 'instant'});
  });

  function draw() {
    const {stage, passed, done} = record, onward = passed !== null && stage < last, wrong = !ui.hint.hidden && ui.hint.classList.contains('is-wrong');
    for (const [i, item] of items.entries()) {
      const is = done || i < stage || i === stage && passed !== null;
      item.classList.toggle('is-done', is);
      item.querySelector('.step-result').textContent = is ? 'Done' : '';
      if (i === stage) titles[i].setAttribute('aria-current', 'step'); else titles[i].removeAttribute('aria-current');
    }
    answer.box.firstChild.hidden = record.shown || record.misses < TRIES || passed !== null && !wrong;
    answer.lines.hidden = !record.shown;
    ui.reset.hidden = same(ui.code.value, passed ?? record.base);
    ui.run.disabled = busy;
    ui.stop.hidden = !busy;
    ui.run.classList.toggle('primary', !onward && !(done && stage === last));
    ui.next.hidden = !onward;
    ui.next.textContent = `Go to step ${stage + 2}`;
    ui.done.hidden = !(done && stage === last);
    drawEditor();
  }
  function showResult() {
    const {output = '', status = '', ran} = result;
    ui.output.textContent = output;
    ui.output.classList.toggle('has-output', Boolean(output));
    ui.output.classList.toggle('is-stale', ran !== undefined && ran !== ui.code.value);
    if (!busy) tell(status);
  }
  // The editor and the run go to the step in `record`, and only that step is open.
  function enter() {
    const {number, answer: whole, why, wanted} = step();
    bodies[record.stage].append(ui.bench);
    for (const i of steps.keys()) unfold(i, i === record.stage);
    ui.code.value = record.source;
    ui.hint.hidden = true;
    if (ui.compare) {
      ui.compare.hidden = true;
      ui.compare.querySelector('figure:last-child svg').outerHTML = pixels(wanted.slice(0, 64));
    }
    if (ui.counts) ui.counts.hidden = true;
    answer.lines.replaceChildren(make('p', {textContent: `This is one program that passes step ${number}. Other programs can pass too.`}),
      make('pre', {className: 'code-block', tabIndex: 0}), make('p', {innerHTML: why}));
    answer.lines.querySelector('pre').append(make('code', {textContent: whole.trimEnd()}));
    result = {};
    if (record.passed !== null) judged({pass: true, head: `Step ${number} done.`, text: step().pass}, record.passed, {});
    showResult();
    draw();
  }
  function judged({pass, head, text}, source, {output, error}) {
    ui.hint.replaceChildren(make('strong', {textContent: head}), ' ', make('span', {innerHTML: text}));
    ui.hint.classList.toggle('is-wrong', !pass);
    ui.hint.hidden = false;
    if (output !== undefined && ui.compare) {
      ui.compare.hidden = Boolean(error);
      ui.compare.querySelector('[data-yours] svg').outerHTML = pixels(numbersIn(output));
    }
    if (!pass) Object.assign(record, missed(record, source, record.base));
    else if (record.passed === null) { record.passed = source; if (record.stage === last) record.done = true; }
  }

  async function run() {
    if (busy) return;
    const source = ui.code.value, now = result = {ran: source}, fix = step();
    busy = true;
    ui.hint.hidden = true;
    if (ui.compare) ui.compare.hidden = true;
    if (ui.counts) ui.counts.hidden = true;
    tell('');
    ui.output.textContent = '';
    ui.output.classList.remove('has-output', 'is-stale');
    draw();
    // One mistake can stop the simulated GPU. The page says so in a hint and does not run the program, as in a lesson.
    let verdict = early(source);
    if (verdict) now.status = 'The program was not run.';
    else try {
      await onGPU(client, async ask => {
        let reply;
        const shown = async text => {
          const got = await ask(text, {counts: !reply && Boolean(fix.counts), timeline: Boolean(fix.timeline)});
          if (!reply) { reply = got; present(now, got, text); }
          return got;
        };
        verdict = await check({fix, isTask: true}, source, shown, record.misses);
        return reply.problem ? 'no-compiler' : reply.late ? 'timed-out' : reply.error ? 'program-failed' : 'done';
      }, text => { if (!over) tell(text, /(\d+)%$/.exec(text)?.[1] ?? null); });
    } catch (error) {
      Object.assign(now, {status: error.message, missed: true});
    }
    busy = false;
    if (over) return;
    if (heard) {
      heard = false;
      const now = read(id), theirs = workIn(now), cleared = stored && !Object.keys(now).length;
      // Another tab started the project again, or went further: its work counts.
      if (cleared || far(theirs) > far(record)) { Object.assign(record, theirs); stored = !cleared; enter(); return; }
    }
    if (verdict && !now.missed) {
      // A program that is changed after its step has passed does not take the pass away.
      const head = verdict.pass ? (record.stage === last ? 'Your program is right.' : `Step ${record.stage + 1} done.`)
        : record.passed !== null ? `Step ${record.stage + 1} is done, but this program does not pass its check.` : 'Not right yet.';
      judged({...verdict, head}, source, now);
    }
    showResult();
    save();
    draw();
  }
  function present(now, {output, error, late, problem, counts, ...timed}, source) {
    const {line, text} = error ? friendly(error, FILE) : {};
    now.line = line;
    now.error = Boolean(error);
    now.output = output + (error ? `${line ? `Line ${line}: ` : ''}${text}\n` : '');
    now.missed = Boolean(problem || late);
    now.status = problem ?? (late ? 'The program ran for 20 seconds and did not end, so it was stopped. Look for a loop that never ends.' :
      /^MissingWait\b/m.test(error ?? '') ? 'The program ran to its end, but the runtime found a missing wait. Output shows the message.' :
      error ? `The program stopped with an error${line ? ` at line ${line}` : ''}. Output shows the error message.` : 'The program ran to its end.');
    if (over) return;
    ui.output.textContent = now.output;
    ui.output.classList.toggle('has-output', Boolean(now.output));
    // What the simulated GPU counted, or the timeline in the model, below Output, when the step asks for it.
    // A missing wait is an error, and the timeline is still worth seeing.
    if (ui.counts) {
      const html = (error ? '' : countsHtml(step().counts, counts, source)) || (error && !/MissingWait/.test(error) ? '' : timelineHtml(step().timeline, timed, source));
      ui.counts.querySelector('[data-counts-body]').innerHTML = html;
      ui.counts.hidden = !html;
    }
  }
  function goOn() {
    if (busy || record.passed === null) return;
    // What the learner has typed since the pass goes along. Reset brings back the program that passed.
    Object.assign(record, FIRST, {stage: record.stage + 1, base: record.passed, source: ui.code.value, done: record.done});
    enter(); save();
    const title = titles[record.stage];
    title.focus({preventScroll: true});
    title.scrollIntoView({block: 'start', behavior: 'instant'});
  }

  const wait = make('p', {className: 'small'});
  wait.setAttribute('role', 'status');
  const again = make('button', {type: 'button', className: 'lesson-quiet', textContent: 'Start this project again'}), line = make('p', {className: 'lesson-again'});
  line.append(again);
  article.append(line, wait);
  listen(again, 'click', () => {
    if (busy) { wait.textContent = 'Wait until the program has ended, or choose Stop. Then start again.'; return; }
    if (worthKeeping() && !confirm('Start this project again? This clears your program and the done marks of its steps. The lessons stay as they are.')) return;
    forget(id);
    stored = false;
    Object.assign(record, FIRST);
    ui.storage.textContent = wait.textContent = '';
    enter();
    const title = article.querySelector('h1');
    title.tabIndex = -1;
    title.focus({preventScroll: true});
    scrollTo(0, 0);
  });
  listen(ui.run, 'click', run);
  listen(ui.stop, 'click', () => leave(client));
  listen(ui.next, 'click', goOn);
  listen(ui.code, 'input', () => {
    wait.textContent = '';
    ui.output.classList.toggle('is-stale', result.ran !== undefined && result.ran !== ui.code.value);
    save(true); draw();
  });
  listen(ui.reset, 'click', () => {
    if (busy || !confirm(record.passed === null ? 'Bring back your program as it was when this step began?' : 'Bring back your program as it was when it passed?')) return;
    record.source = record.passed ?? record.base;
    ui.code.value = record.source;
    save(); draw();
    ui.run.focus();
  });
  // Another tab has gone on with this project. A program that runs here ends first.
  listen(window, 'storage', event => {
    if (event.key !== key(id) && event.key !== null) return;
    if (busy) { heard = true; return; }
    Object.assign(record, workIn(read(id)));
    stored = Object.keys(read(id)).length > 0;
    enter();
  });
  listen(window, 'pageshow', event => { if (event.persisted && stored && !Object.keys(read(id)).length) location.reload(); });
  const size = new ResizeObserver(() => drawEditor());
  size.observe(ui.code.parentElement);
  ui.reset.textContent = 'Undo this step';
  ui.run.textContent = 'Run and check';
  enter();
  // The program is made ready ahead of its first run, but not one that the page would not run.
  warmUp(early(record.source) ? given : record.source);
  article.dataset.ready = '';
  return () => {
    save();
    over = true;
    size.disconnect();
    if (busy) leave(client);
    ends.forEach(end => end());
  };
}
