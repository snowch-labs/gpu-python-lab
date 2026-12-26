// SPDX-License-Identifier: MIT
// The card that starts or continues the course, how much of each chapter is done, and the done marks
// beside the lessons on a chapter's page.
import {isRecord, read, works} from './records.mjs';

// The first lesson that is not done is the one to continue with.
export function plan(done) {
  const count = done.filter(Boolean).length, next = done.indexOf(false);
  return {state: !count ? 'start' : next < 0 ? 'finished' : 'continue', next: next < 0 ? null : next, count};
}

// What a chapter's row says once the learner has done some of it.
export const progress = done => {
  const count = done.filter(Boolean).length;
  return count === done.length ? 'Done' : count ? `${count} of ${done.length} done` : '';
};
const isDone = ({key}) => read(key).done === true;
const steps = row => Number(row.dataset.steps);

// The list of lessons on a chapter's page.
function showLessons() {
  const items = [...document.querySelectorAll('li[data-lesson]')], done = items.map(item => isDone({key: item.dataset.lesson})), {state, next} = plan(done);
  for (const [i, item] of items.entries()) {
    item.classList.toggle('is-done', done[i]);
    item.querySelector('[data-state]').textContent = done[i] ? 'Done' : state === 'continue' && i === next ? 'Next' : '';
  }
}

// The home page has the lessons as data: it lists chapters. Returns the chapter where the learner is.
function showCourse(chapters) {
  const lessons = chapters.flatMap(chapter => chapter.lessons.map(lesson => ({...lesson, chapter})));
  const done = lessons.map(isDone), {state, next, count} = plan(done);
  for (const chapter of chapters) {
    const row = document.querySelector(`[data-chapter="${chapter.folder}"]`), own = chapter.lessons.map(isDone);
    row.classList.toggle('is-done', own.every(Boolean));
    row.querySelector('[data-state]').textContent = progress(own);
  }
  // A project is optional: it counts for itself, and not towards the course.
  for (const row of document.querySelectorAll('[data-project]')) {
    const {done: finished, stage, passed} = read(row.dataset.project), count = (Number.isSafeInteger(stage) && stage > 0 ? Math.min(stage, steps(row) - 1) : 0) + (typeof passed === 'string' ? 1 : 0);
    row.classList.toggle('is-done', finished === true);
    row.querySelector('[data-state]').textContent = finished === true ? 'Done' : count ? `${count} of ${steps(row)} steps done` : 'Optional';
  }
  const card = document.querySelector('[data-next]'), part = name => card.querySelector(`[data-next-${name}]`), link = part('link');
  part('progress').textContent = (count ? `${count} of ${lessons.length} done. ` : '') + (works() ? 'Your progress is kept in this browser.' : 'This browser does not keep your progress. Its settings may not allow it.');
  if (state === 'finished') {
    // The card names the next planned chapter, and leads back to the last chapter's list.
    const {folder, number, title} = chapters.at(-1), {planned} = card.dataset;
    part('label').textContent = planned ? 'Every lesson so far is done' : 'Every lesson is done';
    part('title').textContent = planned ? `${planned} is planned` : 'Well done';
    link.textContent = `Review Chapter ${number}`;
    link.setAttribute('aria-label', `Review Chapter ${number}: ${title}`);
    link.href = `${folder}/`;
    return chapters.at(-1);
  }
  const {name, folder, chapter} = lessons[next], word = {start: 'Start', continue: 'Continue'}[state];
  part('label').textContent = {start: 'Start', continue: 'Continue where you left off'}[state];
  part('title').textContent = name;
  link.textContent = word;
  link.setAttribute('aria-label', `${word}: ${name}`);
  link.href = `${chapter.folder}/${folder}/`;
  return state === 'continue' ? chapter : null;
}

// Draws the page that is open, and gives back what ends it.
// The rules page shows the rule of each lesson where the learner has walked through step 3, which ends with it.
export function showRules() {
  const items = [...document.querySelectorAll('[data-rule]')];
  if (!items.length) return;
  document.querySelector('[data-rules-list]').classList.add('is-ready');
  for (const item of items) {
    const {done, walked} = read(item.dataset.rule);
    item.hidden = !(done === true || walked === true);
  }
  for (const section of document.querySelectorAll('[data-rules-chapter]')) section.hidden = !section.querySelector('[data-rule]:not([hidden])');
  const ahead = items.filter(item => item.hidden).length, note = document.querySelector('[data-rules-ahead]');
  document.querySelector('[data-rules-none]').hidden = ahead < items.length;
  note.hidden = !ahead || ahead === items.length;
  note.textContent = `${ahead} more ${ahead === 1 ? 'rule comes' : 'rules come'} with the lessons ahead.`;
}

export function mountHome() {
  const course = document.querySelector('[data-course]');
  const show = () => { showRules(); return course ? showCourse(JSON.parse(course.textContent)) : showLessons(); };
  const here = show();
  // The part that the card leads to is open, once, when the page opens.
  if (here) for (const part of document.querySelectorAll('main > details.home-part')) part.open = Boolean(part.querySelector(`[data-chapter="${here.folder}"]`));
  const heard = event => { if (isRecord(event.key)) show(); };
  addEventListener('storage', heard);
  return () => removeEventListener('storage', heard);
}
