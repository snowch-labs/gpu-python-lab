// SPDX-License-Identifier: MIT
// Turns the content into pages. A lesson's four steps are all open here, so the page is whole
// without scripts or a runtime. src/steps.mjs then shows one at a time. The names step,
// data-step, lesson-code and lesson-run are the ones it looks for.
// The texts of a lesson are HTML, written by the course. Programs and titles are plain text.
import {nameOf} from './content/course.mjs';
import {pixels} from './src/picture.mjs';
import {NO_RUNTIME, WAIT} from './src/map.mjs';

const esc = text => String(text).replace(/[&<>"]/g, char => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'}[char]));
const plain = text => `<pre class="code-block" tabindex="0"><code>${esc(text)}</code></pre>`;
// Both warnings are in the shared introduction, which opens at a learner's first run. They also begin the
// Source and licences part of every page. Their words are fixed: runtime_pin.py looks for them.
const WARNINGS = '<p>Use trusted code only. Keep secrets out of the guest, the simulated computer part that runs your programs here.</p>\n';
const INDEPENDENT = '<p>This is an independent project. NVIDIA did not make, sponsor or endorse it. Your programs run on a simulator, GPGPU-Sim, not on an NVIDIA GPU. NVIDIA, CUDA, GPUDirect, RAPIDS and Nsight are trademarks or registered trademarks of NVIDIA Corporation or its affiliates in the U.S. and other countries. Other names of NVIDIA software, such as cuFile, KvikIO and NCCL, may be trademarks of NVIDIA too. This course uses the names only to say what it teaches and which programs run here.</p>\n<p>This course is for learning. It may have mistakes, and it comes with no warranty: see the MIT licence. Check NVIDIA\'s documentation before you rely on anything it says about NVIDIA\'s products.</p>\n';
const SHELL = ['app-status.css', 'code-runner.css', 'manuals.css', 'manual-reader.css', 'runtime-recovery.css', 'course-parts.css'];
const REPORT = 'https://github.com/snowch-labs/course-and-lab-shared/blob/main/docs/licence-compliance-and-remediation.md#report-a-concern';

function page(course, {title, about, up, body, main}) {
  return `<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark">
<meta http-equiv="Content-Security-Policy" content="default-src 'self'; script-src 'self'; frame-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'">
<title>${esc(title)}</title>
${about ? `<meta name="description" content="${esc(about)}">\n` : ''}<link rel="icon" href="${up}app/icon.svg" type="image/svg+xml">
${SHELL.map(file => `<link rel="stylesheet" href="${up}app/shell/${file}">`).join('\n')}
<link rel="stylesheet" href="${up}app/gpu.css">
<script src="${up}app/theme.js"></script>
<script type="module" src="${up}app/app.mjs"></script>
<a class="skip" href="#main">Skip to the content</a>
<header class="site-header">
<a class="brand" href="${up || './'}"><span aria-hidden="true">${esc(course.mark)}</span> <span>${esc(course.name)}</span></a>
<div class="header-actions"></div>
</header>
<main id="main" tabindex="-1"${main ? ` class="${main}"` : ''}>
${body}
</main>
<footer>
<details class="source-details">
<summary><h2 id="source-title">Source and licences</h2></summary>
<section id="source-and-licences" tabindex="-1" aria-labelledby="source-title">
${course.block && WARNINGS}${INDEPENDENT}${course.block}<p>You may use, change and share this course under the <a href="${up}LICENSE.txt">MIT licence</a>. The source of the course is in the <a href="${course.repository}">course repository</a>. The header and the code runner are from the <a href="https://github.com/snowch-labs/course-and-lab-shared">shared course project</a>, under the same licence. The header's icons are Material Symbols by Google, under the <a href="${up}app/shell/header-controls.LICENSE.txt">Apache License 2.0</a>. The compiled kernels that the course keeps ready hold small parts of Numba, LLVM libc and the runtime, under their own licences: see <a href="${up}content/NOTICE.txt">the notice for the compiled kernels</a>.</p>
${course.block ? '' : `<p><a href="${REPORT}">Report a licence concern</a></p>
`}</section>
</details>
</footer>
</html>
`;
}

// The whole site while the course is offline. It is also the page for every lesson's address,
// so it names no file beside it.
export const offlinePage = course => `<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark">
<meta name="robots" content="noindex">
<title>${esc(course.name)} is not available now</title>
<style>:root{color-scheme:light dark}body{max-width:34rem;margin:0 auto;padding:3rem 1.25rem;font:1.0625rem/1.6 system-ui,sans-serif}h1{line-height:1.25}a{display:inline-flex;min-height:44px;align-items:center}</style>
<main>
<h1>${esc(course.name)} is not available now</h1>
<p>The course is not online now. Nothing is wrong with your device.</p>
<p>If you did lessons here before, your work is still kept in this browser, unless you clear its data.</p>
<p><a href="${course.repository}">The course repository</a><br><a href="LICENSE.txt">The course's MIT licence</a><br><a href="${REPORT}">Report a licence concern</a></p>
</main>
</html>
`;

// The parts of the plan, with each chapter's number and, for a chapter that has pages, the chapter.
export function contents(plan, chapters) {
  let number = 0;
  const seen = new Set(), parts = plan.map(part => ({...part, chapters: part.chapters.map(item => {
    const live = chapters.find(({folder}) => folder === item.folder);
    number++;
    if (seen.has(item.folder)) throw Error(`The plan has the chapter ${item.folder} twice.`);
    seen.add(item.folder);
    if (!live && !(item.title && item.summary)) throw Error(`The chapter ${item.folder} has no pages, so plan.mjs needs its title and summary.`);
    return {...item, number, live};
  })}));
  for (const {folder} of chapters) if (!seen.has(folder)) throw Error(`The chapter ${folder} is not in plan.mjs.`);
  return {parts, total: number, open: parts.findIndex(part => part.chapters.some(({live}) => live))};
}
// The usual names of what the lessons teach, so that a learner who looks for one of them finds it.
const topicsOf = units => units.flatMap(({topics = []}) => topics);
const about = (text, units) => [text, topicsOf(units).join(', ')].filter(Boolean).join(' Topics: ') + (topicsOf(units).length ? '.' : '');
// Under the title of a chapter, without a name that the title holds already.
const named = (title, units) => `<span class="home-topics"><span class="visually-hidden">Topics: </span>${esc(topicsOf(units).filter(topic => !title.toLowerCase().includes(topic.toLowerCase())).join(', '))}</span>`;
// One row for each chapter. Its lessons are on the chapter's page.
const liveChapter = ({number, folder, title, units}) => `<li><a href="${folder}/" data-chapter="${folder}"><span class="n"><span class="visually-hidden">Chapter </span>${number}</span> <span class="what">${esc(title)}</span> <span class="state" data-state></span> ${named(title, units)}</a></li>`;
const plannedChapter = ({number, title}) => `<li><span class="home-planned"><span class="n"><span class="visually-hidden">Chapter </span>${number}</span> <span class="what">${esc(title)}</span> <span class="state">Planned</span></span></li>`;
// Every part has the same form, whether its chapters are ready or not, so the page shows the whole course.
// The project at the end of a part. It is optional, so it does not count in the course's progress.
const projectRow = ({key, title, steps}) => `<li><a href="${key}/" data-project="${key}" data-steps="${steps.length}"><span class="n"></span> <span class="what">Project: ${esc(title)}</span> <span class="state" data-state>Optional</span></a></li>`;
const partOf = ({title, summary, chapters, projects}, i, open) => `<details class="home-part"${open ? ' open' : ''}>
<summary><span><span class="home-label">Part ${i + 1}</span> <h3>${esc(title)}</h3></span></summary>
<p class="home-small">${esc(summary)}</p>
<ol class="home-rows">
${[...chapters.map(chapter => chapter.live ? liveChapter(chapter.live) : plannedChapter(chapter)), ...projects.map(projectRow)].join('\n')}
</ol>
</details>`;
// The lessons in course order, for the card and the counts in home.mjs.
const lessonData = chapters => JSON.stringify(chapters.map(({folder, number, title, units}) => ({folder, number, title,
  lessons: units.map(unit => ({key: unit.key, folder: unit.folder, name: unit.isTask ? `Task ${unit.title}` : nameOf(unit)}))}))).replace(/</g, '\\u003c');

export function homePage(course) {
  const {parts, total, open} = contents(course.plan, course.chapters), ready = course.chapters.length;
  const next = ready < total ? ` data-planned="Chapter ${ready + 1}"` : '';
  const first = course.chapters[0], start = first.units[0];
  return page(course, {title: `${course.heading} · ${course.name}`, about: course.lead, up: '', main: 'home-main', body: `<h1>${esc(course.heading)}</h1>
<p class="lead">${esc(course.lead)}</p>
<p class="how-link"><a href="${course.how.folder}/">${esc(course.how.question)}</a></p>
<ul class="home-facts">
${course.facts.map(fact => `<li>${esc(fact)}</li>`).join('\n')}
</ul>
<p class="notice no-runtime">This course is being built. You can read the lessons, but programs cannot run here yet.</p>
<section class="home-next" aria-labelledby="next-label" data-next${next}>
<div><p class="home-label" id="next-label" data-next-label>Start</p>
<p class="home-next-title" data-next-title>${esc(nameOf(start))}</p>
<p class="home-small" data-next-progress>Your progress is kept in this browser.</p></div>
<a class="button primary" href="${first.folder}/${start.folder}/" aria-label="Start: ${esc(nameOf(start))}" data-next-link>Start</a>
</section>
<h2>Contents</h2>
<p class="rules-link"><a href="${course.topics}/">Find a topic</a>: ${course.examples.map(esc).join(', ')} and more, from A to Z</p>
${parts.map((part, i) => partOf({...part, projects: course.projects.filter(project => project.part === i)}, i, i === open)).join('\n')}
<p class="rules-link"><a href="${course.rules}/">Rules so far</a>: the rule of each lesson, in one place</p>
<script type="application/json" data-course>${lessonData(course.chapters)}</script>
<p class="small">This is an independent project. NVIDIA did not make, sponsor or endorse it. NVIDIA, CUDA and the other names of NVIDIA products in this course are trademarks or registered trademarks of NVIDIA Corporation or its affiliates.</p>
<p class="place"><a href="/">All courses</a></p>`});
}

// The page behind the question on the home page: how the course can run its programs here.
// One machine of the picture on the page that answers the first question.
const box = item => {
  if (Array.isArray(item)) return `<div class="how-row">${item.map(box).join('')}</div>`;
  if (item.yours) return `<div class="how-part is-yours">${esc(item.yours)}</div>`;
  return `<div class="how-part">${esc(item.name ?? item)}${(item.holds ?? []).map(box).join('')}</div>`;
};
const machine = (course, {name, chapter, boxes, between, text}) => `<div class="how-machine">
<p class="how-name"><strong>${esc(name)}</strong>${course.chapters.some(({folder}) => folder === chapter) ? '' : ' <span class="how-planned">Planned</span>'}</p>
${boxes.map(box).join('\n')}${between ? `\n<p class="how-link-between">${esc(between)}</p>` : ''}
<p class="how-text">${esc(text)}</p>
</div>`;
const machines = (course, {title, list}, start = '') => `<p class="how-pick">${esc(title)}</p>${start}
<div class="how-machines">
${list.map(item => machine(course, item)).join('\n')}
</div>`;
export function howPage(course) {
  const {question, answer, steps, machines: inside, desk, see, real, different, more, work} = course.how;
  const list = (title, rows) => `<section><h2>${title}</h2><ul>\n${rows.map(([name, text]) => `<li><strong>${esc(name)}</strong> ${esc(text)}</li>`).join('\n')}\n</ul></section>`;
  return page(course, {title: `${question} · ${course.name}`, up: '../', body: `<p class="place"><a href="../">Contents</a></p>
<h1>${esc(question)}</h1>
<p class="lead">${esc(answer)}</p>
<p class="notice no-runtime">Programs cannot run here yet. You can read the lessons.</p>
<figure class="how-map">
<p class="how-you">You press Run</p>
<div class="how-browser">
<p class="how-label">All of this happens in your browser</p>
<ol>
${steps.map(([name, text]) => `<li><strong>${esc(name)}</strong><span>${esc(text)}</span></li>`).join('\n')}
</ol>
${machines(course, inside)}
</div>
${desk ? `${machines(course, desk, '\n<div class="how-desk">\n<p class="how-label">On your desk</p>')}\n</div>\n` : ''}<p class="how-you">${esc(see)}</p>
</figure>
<div class="how-two">
${list('What is real', real)}
${list('What is different', different)}
</div>
${more.map(({title, text, link}) => `<h2>${esc(title)}</h2>\n<p>${esc(text)}</p>${link ? `\n<p class="how-link"><a href="${link.href}">${esc(link.name)}</a></p>` : ''}`).join('\n')}
<h2>Where your work is kept</h2>
<p>${esc(work)}</p>
<p><a class="button primary" href="../">Go to the lessons</a></p>`});
}

// The one sentence that a lesson asks the learner to remember, without its label, with a capital first letter.
export const ruleOf = ({after = ''}) => after.match(/<p class="takeaway"><strong>Remember:<\/strong> ([\s\S]*?)<\/p>/)?.[1].replace(/^[a-z]/, letter => letter.toUpperCase());

// Every lesson's rule in one place, in the order of the lessons. A script shows only the rules
// that the learner has seen in their lessons. Without scripts, all of them stand here.
export function rulesPage(course) {
  const chapters = course.chapters.map(chapter => ({chapter, units: chapter.units.filter(ruleOf)})).filter(({units}) => units.length);
  return page(course, {title: `Rules so far · ${course.name}`, up: '../', body: `<p class="place"><a href="../">Contents</a></p>
<h1>Rules so far</h1>
<p class="lead">Each lesson ends with one rule to remember. Here they stand together, in the order of the lessons. A rule shows here once you have seen it in its lesson.</p>
<p class="notice no-runtime">Programs cannot run here yet. You can read the lessons.</p>
<p class="rules-none" data-rules-none hidden>No rules yet. The first one comes at the end of lesson 1.1.</p>
<div class="rules-list" data-rules-list>
${chapters.map(({chapter, units}) => `<section class="rules-chapter" data-rules-chapter aria-labelledby="rules-${chapter.folder}">
<h2 id="rules-${chapter.folder}">Chapter ${chapter.number}: ${esc(chapter.title)}</h2>
<ul class="rules">
${units.map(unit => `<li data-rule="${unit.key}"><p>${ruleOf(unit)}</p><a href="../${chapter.folder}/${unit.folder}/"><span class="rules-n">${unit.number}</span> ${esc(unit.title)}</a></li>`).join('\n')}
</ul>
</section>`).join('\n')}
</div>
<p class="rules-ahead" data-rules-ahead hidden></p>
<p><a class="button primary" href="../">Go to the lessons</a></p>`});
}

// Every topic from A to Z, with the lesson that teaches it. A topic stands in one lesson only.
export const topicsPage = course => page(course, {title: `Find a topic · ${course.name}`, about: `The topics of the course from A to Z, each with its lesson: ${course.examples.join(', ')} and more.`, up: '../', body: `<p class="place"><a href="../">Contents</a></p>
<h1>Find a topic</h1>
<p class="lead">The usual names of what this course teaches, from A to Z. Each one leads to its lesson.</p>
<p class="notice no-runtime">Programs cannot run here yet. You can read the lessons.</p>
<ul class="home-rows">
${course.chapters.flatMap(chapter => chapter.units.flatMap(unit => (unit.topics ?? []).map(topic => ({topic, unit})))).sort((a, b) => a.topic.localeCompare(b.topic, 'en', {sensitivity: 'base'}))
    .map(({topic, unit}) => `<li><a href="../${unit.key}/"><span class="what">${esc(topic)}</span> <span class="topic-lesson">${esc(unit.isTask ? `Task of chapter ${unit.chapter.number}: ${unit.title}` : nameOf(unit))}</span></a></li>`).join('\n')}
</ul>`});

export const chapterPage = (course, chapter) => page(course, {title: `Chapter ${chapter.number}: ${chapter.title} · ${course.name}`, about: about(chapter.lead, chapter.units), up: '../', body: `<p class="place"><a href="../">Contents</a></p>
<h1>Chapter ${chapter.number}: ${esc(chapter.title)}</h1>
<p class="lead">${esc(chapter.lead)}</p>
<p class="notice no-runtime">Programs cannot run here yet. You can read the lessons.</p>
<ol class="lessons">
${chapter.units.map(unit => `<li data-lesson="${unit.key}"><a href="${unit.folder}/"><span class="tick" aria-hidden="true"></span><span class="n">${unit.isTask ? 'Task' : unit.number}</span><span class="what"><span class="name">${esc(unit.title)}</span> <span class="objective">${esc(unit.objective)}</span></span><span class="state" data-state></span></a></li>`).join('\n')}
</ol>
<p class="rules-link"><a href="../${course.rules}/">Rules so far</a></p>`});

function editor(source) {
  const rows = source.replace(/\n$/, '').split('\n').length;
  return `<section class="lesson-code" aria-label="Program">
<div class="bar"><label for="program">program.py</label><button type="button" class="reset-button" data-reset hidden>Reset</button></div>
<div class="editor"><pre class="numbers" data-numbers aria-hidden="true">${Array.from({length: rows}, (_, i) => i + 1).join('\n')}</pre>
<textarea id="program" data-code wrap="off" spellcheck="false" autocorrect="off" autocapitalize="off" autocomplete="off" rows="${rows}">
${esc(source)}</textarea></div>
<p class="edit-note" data-storage role="status"></p>
</section>`;
}
const pictures = figures => `<div class="pictures">${figures.map(([caption, values, name]) => `<figure${name ? ` data-${name}` : ''}>${pixels(values)}<figcaption>${caption}</figcaption></figure>`).join('')}</div>`;
// What each place of the picture says, for a page without scripts and for paper. A picture of the
// learner's own run says how to draw it, or that it cannot be drawn here.
const walk = ({places, map}) => `<ol class="map-list">
${places.map(({from, to, say}) => `<li>${from === to ? `Line ${from}` : `Lines ${from} to ${to}`}: ${say}</li>`).join('\n')}
</ol>${map.live ? `\n<p class="map-wait needs-runtime">${WAIT}</p><p class="map-wait no-runtime">${NO_RUNTIME}</p>` : ''}`;

const runCard = ({picture, task, counts, cycles, timeline}) => `<section class="lesson-card lesson-run" aria-label="Run">
<p class="no-runtime">Programs cannot run here yet. You can still read what the program does.</p>
<div class="needs-runtime">
<div class="controls"><button type="button" class="primary" data-run>Run</button><button type="button" data-stop hidden>Stop</button><a class="source-link" href="#source-and-licences" data-source-link>Source and licences</a></div>
<p class="run-status" data-status role="status">Not run yet.</p>
<progress class="load-bar" data-bar max="100" aria-label="Getting ready" hidden></progress>
${picture ? `<div data-compare hidden>${pictures([['Your picture', [], 'yours'], ['Wanted', picture]])}</div>
` : ''}${task ? '<div class="lesson-feedback" data-fix-feedback role="status" hidden></div>\n' : ''}<h3 id="output-title">Output</h3>
<pre class="output" data-output tabindex="0" aria-labelledby="output-title" data-empty="Output appears here after you run the program."></pre>
${counts || cycles || timeline ? `<section class="counts" data-counts aria-labelledby="counts-title" hidden><h3 id="counts-title">${timeline ? 'The timeline in the model' : cycles ? 'What the model GPU counted' : 'What the simulated GPU counted'}</h3><div data-counts-body></div>
${timeline ? '' : `<p class="small counts-note">${cycles ? 'These are cycles of the model GPU, not times of a real GPU.' : 'These are counts of the simulated GPU, not times.'}</p>`}</section>
` : ''}</div>
</section>`;

export function lessonPage(course, chapter, unit) {
  const {units} = chapter, at = units.findIndex(({key}) => key === unit.key), before = units[at - 1], after = units[at + 1], lesson = !unit.isTask, {fix} = unit;
  const following = course.chapters[course.chapters.indexOf(chapter) + 1];
  const next = after ? {href: `../${after.folder}/`, text: `Next: ${nameOf(after)}`} : following ? {href: `../../${following.folder}/`, text: `Next: Chapter ${following.number}: ${following.title}`} : {href: '../', text: `Back to Chapter ${chapter.number}`};
  const step = (name, title, body) => `<li class="step" data-step="${name}">
<h2 class="step-title" id="step-${['read', 'run', 'why', 'fix'].indexOf(name) + 1}">${title}</h2>
<div class="step-body">
${body}
</div>
</li>`;
  const done = `<div class="lesson-done" data-done hidden><p><strong>${lesson ? `Lesson ${unit.number}` : `Chapter ${chapter.number}`} done.</strong> ${unit.done}</p><a class="button primary" href="${next.href}">${esc(next.text)}</a></div>`;
  const form = lesson ? `<div class="lesson-form is-steps">
<ol class="steps">
${step('read', 'Read the program and guess', `${editor(unit.program)}
<div class="lesson-predict">
<p class="lesson-question" id="question">${unit.question}</p>
<fieldset class="lesson-choices" data-choices aria-labelledby="question">
${Object.entries(unit.choices).map(([letter, out]) => `<label class="lesson-choice"><input type="radio" name="guess" value="${letter}" autocomplete="off"><span class="lesson-letter">${letter}</span><code class="lesson-out">${esc(out)}</code></label>`).join('\n')}
</fieldset>
</div>`)}
${step('run', 'Run the program', runCard({counts: Boolean(unit.counts), cycles: Boolean(unit.cycles || unit.fix.cycles), timeline: Boolean(unit.timeline || unit.fix?.timeline)}))}
${step('why', 'What happened', `<div class="lesson-feedback" data-guess-feedback>${unit.why['']}</div>
<div class="lesson-explain explain-box" data-explain>
<p>${unit.mapIntro}</p>
<div data-map-box>
${walk(unit)}
</div>
<div class="map-later whole-program" data-after>
<p class="whole-label">The program as a whole</p>
${unit.after}
<p class="rules-link"><a href="../../${course.rules}/">All rules so far</a></p>
</div>
</div>
<details class="lesson-try needs-runtime map-later" open>
<summary>Try a change (optional)</summary>
<p>${unit.tryIt}</p>
</details>`)}
${step('fix', 'Fix a program and check it', `<section class="lesson-fix" data-fix-section aria-label="Fix a program">
<p>${fix.goal}</p>
<div class="wanted-output"><p>Output should show:</p><pre>${esc(fix.wanted)}</pre></div>
<p class="step-how needs-runtime">Change <code>program.py</code> and then choose Run and check.</p>
<p class="look-up" data-look-up hidden>Need to look something up? <button type="button" class="lesson-quiet" data-open-manuals>Open Manuals</button></p>
<div data-fix-source>${plain(fix.program)}</div>
<div class="lesson-feedback" data-fix-feedback role="status" hidden></div>
</section>
${done}`)}
</ol>
<p class="visually-hidden" data-announce role="status"></p>
</div>` : `<div class="lesson-form">
<div class="lesson-card">
${fix.goal}
${fix.given ? pictures([['Now', fix.given], ['Wanted', fix.wanted]]) : `<div class="wanted-output"><p>Output should show:</p><pre>${esc(fix.shows)}</pre></div>`}
${editor(fix.program)}
</div>
${runCard({task: true, picture: fix.given && fix.wanted, cycles: Boolean(fix.cycles), timeline: Boolean(fix.timeline)})}
${done}
</div>`;
  return page(course, {title: `${nameOf(unit)} · ${course.name}`, about: about(unit.objective, [unit]), up: '../../', body: `<p class="place" id="place"><a href="../">Chapter ${chapter.number}: ${esc(chapter.title)}</a> <span>${lesson ? `Lesson ${at + 1} of ${chapter.lessons.length}` : 'Chapter task'}</span></p>
<article data-lesson="${unit.key}"${lesson ? '' : ` data-parts="${units.map(part => part.key).join(' ')}"`}>
<h1 aria-describedby="place">${esc(nameOf(unit))}</h1>
<div class="intro">
${unit.intro}
</div>
${form}
<p class="small sim-note">Your programs run on a simulated GPU inside this page. It shows what a program does, not how fast a real GPU is.</p>
</article>
<nav class="pager" aria-label="Lessons">${before ? `<a href="../${before.folder}/" rel="prev">Previous: ${esc(nameOf(before))}</a>` : '<a href="../../">Contents</a>'}<a href="${next.href}"${after ? ' rel="next"' : ''}>${esc(next.text)}</a></nav>`});
}

// What NumPy prints for whole numbers: each number as wide as the widest one, an 8 by 8 picture in rows.
const printed = values => {
  const width = Math.max(...values.map(n => String(n).length)), cell = n => String(n).padStart(width);
  const rows = Array.from({length: 8}, (_, r) => `[${values.slice(8 * r, 8 * r + 8).map(cell).join(' ')}]`);
  return `[${rows.join('\n ')}]${values.length > 64 ? `\n[${values.slice(64).join(' ')}]` : ''}`;
};
// A project: one program in steps. Without scripts every step is open, and the program is the one of step 1.
// project.mjs moves the program and its run into the step that the learner is at.
export function projectPage(course, project) {
  const {key, steps, finished} = project, up = '../../', part = course.plan[project.part];
  const later = course.chapters.find(chapter => chapter.number > contents(course.plan, course.chapters).parts.slice(0, project.part + 1).flatMap(({chapters}) => chapters).length);
  const onward = later ? {href: `${up}${later.folder}/`, text: `Go on to Chapter ${later.number}: ${later.title}`} : {href: up, text: 'Back to the contents'};
  const more = (summary, body) => `<details class="step-more"><summary>${summary}</summary>\n${body}\n</details>`;
  // A project without pictures shows Output as it should look: `shows`, or the numbers in a list.
  const looks = ({wanted, shows}) => project.pictures === false ? esc(shows ?? `[${wanted.join(' ')}]`) : printed(wanted);
  const step = ({title, goal, wanted, shows, lines, help, outline, number}) => `<li class="step">
<h2 class="step-title" id="step-${number}"><button type="button" aria-expanded="true" aria-controls="project-step-${number}"><span class="step-name">${esc(title)}</span> <span class="step-result"></span></button></h2>
<div class="step-body" id="project-step-${number}">
${goal}
${project.pictures === false ? '' : pictures([['Wanted', wanted.slice(0, 64)]])}
<div class="wanted-output"><p>Output should ${lines ? 'end with' : 'show'}:</p><pre class="project-wanted" tabindex="0">${looks({wanted, shows})}</pre></div>
${help.map((text, n) => more(`Hint ${n + 1}`, `<p>${text}</p>`)).join('\n')}
${more('Show an outline', `<p>Each line is one thing to do. Write your own Python for it.</p>\n<ul>\n${outline.map(line => `<li>${esc(line)}</li>`).join('\n')}\n</ul>`)}
</div>
</li>`;
  return page(course, {title: `Project: ${project.title} · ${course.name}`, up, body: `<p class="place" id="place"><a href="${up}">Contents</a> <span>Part ${project.part + 1}: ${esc(part.title)}, optional project</span></p>
<article data-lesson="${key}" data-project>
<h1 aria-describedby="place">Project: ${esc(project.title)}</h1>
<div class="intro">
${project.intro}
</div>
<h2>What your finished program can do</h2>
<p>${finished.text}</p>
${finished.pictures ? pictures(finished.pictures) : ''}
<p class="notice no-runtime">Programs cannot run here yet. You can read the steps.</p>
<ol class="steps" data-project-steps>
${steps.map(step).join('\n')}
</ol>
<div class="lesson-form" data-project-bench>
<div class="lesson-card">
${editor(steps[0].program)}
</div>
${runCard({task: true, picture: project.pictures === false ? null : steps[0].wanted.slice(0, 64), counts: steps.some(step => step.counts), timeline: steps.some(step => step.timeline)})}
<p class="project-next"><button type="button" class="button primary" data-next-step hidden>Go to step 2</button></p>
<div class="lesson-done" data-done hidden><p><strong>Project done.</strong> ${steps.at(-1).pass}</p><a class="button primary" href="${onward.href}">${esc(onward.text)}</a></div>
</div>
<p class="small sim-note">Your programs run on a simulated GPU inside this page. It shows what a program does, not how fast a real GPU is.</p>
</article>
<nav class="pager" aria-label="Lessons"><a href="${up}">Contents</a><a href="${onward.href}">${esc(onward.text)}</a></nav>`});
}
