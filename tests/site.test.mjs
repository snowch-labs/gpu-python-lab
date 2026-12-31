// SPDX-License-Identifier: MIT
// What the published pages may hold.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {build, offline, pinned, rehearsal} from '../build.mjs';
import {COURSE} from '../content/course.mjs';
import {contents} from '../layout.mjs';
import {label} from '../src/machine.mjs';
import {text as saveWords} from '../src/save-words.mjs';
import {readCourseFiles} from '../src/shell/course-files.mjs';
import {defaultRuntimeText, wholeCourseText} from '../src/shell/runtime-offline.mjs';

// The home page, the page that says how the course works, and for each chapter its own page and one for each unit.
// The home page, the page of the first question, the page of rules, the page of topics, and the projects.
const PAGES = COURSE.chapters.reduce((sum, chapter) => sum + 1 + chapter.units.length, 4 + COURSE.projects.length);
const out = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-site-test-'));
await build(out);
const files = fs.readdirSync(out, {recursive: true, withFileTypes: true}).filter(item => item.isFile()).map(item => path.join(item.parentPath, item.name));
test.after(() => fs.rmSync(out, {recursive: true, force: true}));
// The course's own pages. manuals/ holds the manual set's pages: other people's text, as fragments that the
// reader shows, which shared's platform/manuals checks (manuals.test.mjs).
const own = name => name.endsWith('.html') && !/(^|\/)manuals\//.test(path.relative(out, name));

test('no runtime file is in the site or the repository', () => {
  const root = new URL('..', import.meta.url).pathname;
  const kept = fs.readdirSync(root, {recursive: true}).filter(name => !/^(out|\.work|\.git|node_modules)(\/|$)/.test(name));
  for (const name of [...files, ...kept]) assert.ok(!/\.(wasm|gz|zip|whl|bin|o)$|(^|\/)worker\.mjs$/.test(name), name);
});
test('every page says that programs cannot run yet, and asks nothing of other sites', () => {
  const pages = files.filter(own);
  assert.equal(pages.length, PAGES);
  for (const name of pages) {
    const text = fs.readFileSync(name, 'utf8');
    assert.match(text, /[Pp]rograms cannot run here yet/, name);
    for (const [, address] of text.matchAll(/(?:src|<link[^>]*href)="([^"]+)"/g)) assert.ok(!/^(https?:)?\/\//.test(address), address);
    assert.ok(!/ style="|<style|onclick=/.test(text), name);
  }
});
test('every page has its own Source and licences: the two warnings first, then who made it, then the runtime\'s block', async () => {
  const site = path.join(out, 'pinned'), block = '<div data-runtime="a-release">The files of a release</div>\n';
  await build(site, {pin: {runtimes: [{tag: 'a-release'}]}, block});
  const pages = fs.readdirSync(site, {recursive: true}).filter(name => name.endsWith('.html') && !name.startsWith('manuals/'));
  assert.equal(pages.length, PAGES);
  for (const name of pages) {
    const text = fs.readFileSync(path.join(site, name), 'utf8'), [section] = /(?<=<section id="source-and-licences"[^>]*>\n)[^]*?(?=<\/section>)/.exec(text) ?? [''];
    assert.match(section, /^<p>Use trusted code only\. Keep secrets out of the guest\b/, name);
    assert.match(section, /NVIDIA did not make, sponsor or endorse it\./, name);
    assert.match(section, /This course is for learning\. It may have mistakes, and it comes with no warranty/, name);
    assert.ok(section.includes(block), name);
    // The link stands beside Run, on each page that has the button, and not in the header.
    assert.equal(/<div class="controls">(?:(?!<\/div>)[^])* data-run[ >](?:(?!<\/div>)[^])*<\/button><a class="source-link" href="#source-and-licences"[^>]*>Source and licences<\/a><\/div>/.test(text), / data-run[ >]/.test(text), name);
    assert.doesNotMatch(/<header[^]*<\/header>/.exec(text)[0], /source-and-licences/, name);
  }
});
// The names of NVIDIA and its products. content/README.md lists the same names.
const OTHERS = /nvidia|cuda|gpudirect|cufile|kvikio|rapids|magnum|nsight|nccl/i;
test('the pattern of the names of others catches each of them', () => {
  for (const title of ['NVIDIA', 'CUDA streams', 'GPUDirect Storage', 'cuFile', 'KvikIO', 'RAPIDS', 'Magnum IO', 'Nsight Systems', 'NCCL']) assert.match(title, OTHERS, title);
  assert.doesNotMatch('Getting data to the GPU', OTHERS);
});
test('the names of others stand only in plain text', () => {
  // The course, its address, its files and its header carry its own name.
  // The manual set's sources keep their projects' own paths, such as numba/cuda/api.py (manuals/source/).
  for (const name of files) if (!path.relative(out, name).startsWith('manuals/source/')) assert.doesNotMatch(path.relative(out, name), OTHERS);
  for (const name of files.filter(own)) for (const [part] of fs.readFileSync(name, 'utf8').matchAll(/<title>.*?<\/title>|<h1.*?<\/h1>|<header[^]*?<\/header>/g)) assert.doesNotMatch(part, OTHERS, name);
  assert.match(fs.readFileSync(path.join(out, 'index.html'), 'utf8'), /<main[^]*NVIDIA did not make, sponsor or endorse it[^]*<\/main>/);
});
test('with an empty pin the course goes offline: one page, at every address, that needs no other file, and its licence', () => {
  const folder = path.join(out, 'offline');
  offline(folder);
  assert.deepEqual(fs.readdirSync(folder).sort(), ['404.html', 'LICENSE.txt', 'index.html']);
  const [missing, text] = ['404.html', 'index.html'].map(name => fs.readFileSync(path.join(folder, name), 'utf8'));
  assert.equal(missing, text);
  assert.match(text, /<h1>GPU Programming in Python is not available now<\/h1>/);
  assert.ok(!/<script|<link| src=|href="(?!https:|LICENSE\.txt")/.test(text));
  // Emptying runtime.json is enough. The block of the last release may still be there.
  fs.writeFileSync(path.join(folder, 'runtime.json'), '{"runtimes": []}');
  fs.writeFileSync(path.join(folder, 'runtime-block.html'), '<div data-runtime="a-release"></div>');
  assert.deepEqual(pinned(folder), {pin: {runtimes: []}, block: ''});
  fs.writeFileSync(path.join(folder, 'runtime.json'), '{"runtimes": [{"tag": "another"}]}');
  assert.throws(() => pinned(folder), /pins another, but runtime-block\.html is for a-release/);
});
const release = process.env.GPU_RELEASE;
test('with a release pinned, the pages pass the runtime release contract', {skip: !release && 'GPU_RELEASE is not set'}, async () => {
  const trial = rehearsal(release), site = new URL('../out/site', import.meta.url).pathname;
  await build(site, trial);
  try {
    const sources = [...trial.block.matchAll(/href="([^"]+)">([^<]+)<\/a>, /g)];
    assert.ok(sources.length > 5);
    for (const [, href, file] of sources) assert.ok(label(file), `${file} has no plain name: ${href}`);
    assert.match(trial.check('html'), new RegExp(`All ${PAGES} pages pass`));
    const name = 'first-gpu-programs/first-value', file = path.join(site, name, 'index.html'), whole = fs.readFileSync(file, 'utf8');
    for (const part of [trial.block, 'Use trusted code only. ', 'Keep secrets out of the guest', '<a class="source-link" href="#source-and-licences" data-source-link>Source and licences</a>']) {
      assert.equal(whole.split(part).length, 2, part.slice(0, 40));
      fs.writeFileSync(file, whole.replace(part, ''));
      assert.throws(() => trial.check('html'), error => error.stderr.includes(`${name}/index.html`), part.slice(0, 40));
    }
    // Without the link no other name, tag or place of Run gets the page past the check.
    const bare = whole.replace('<a class="source-link" href="#source-and-licences" data-source-link>Source and licences</a>', '');
    for (const run of [/( data-run[^>]*>)[^<]+/, / data-run(?=[ >])/, /<button([^>]* data-run[^>]*>[^<]*)<\/button>/]) {
      const changed = bare.replace(run, (all, one) => all.startsWith('<') ? `<a href="#"${one}</a>` : one ? one + 'Try it' : ' data-run hidden');
      assert.notEqual(changed, bare);
      fs.writeFileSync(file, changed);
      assert.throws(() => trial.check('html'), error => error.stderr.includes(`${name}/index.html`), `${name}: ${run}`);
    }
    fs.writeFileSync(file, whole);
    assert.match(trial.check('site'), /holds no runtime file/);
  } finally { await build(site); trial.done(); }
});
test('the home page answers the first question of a new learner with a link to its own page', () => {
  const home = fs.readFileSync(path.join(out, 'index.html'), 'utf8'), {folder, question} = COURSE.how;
  assert.ok(home.includes(`</p>\n<p class="how-link"><a href="${folder}/">${question}</a></p>\n<ul class="home-facts">`), 'right under the description');
  const page = fs.readFileSync(path.join(out, folder, 'index.html'), 'utf8');
  assert.ok(page.includes(`<h1>${question}</h1>`));
  for (const words of ['What is real', 'What is different', 'What makes this possible in a browser?', 'Where your work is kept']) assert.ok(page.includes(`<h2>${words}</h2>`), words);
  assert.match(page, /ha(s|ve) no part in this course/);
  assert.equal(page.match(/<li><strong>/g).length, COURSE.how.steps.length + COURSE.how.real.length + COURSE.how.different.length);
  // Every machine names a chapter of the plan, and says Planned until that chapter has pages.
  const machines = [...COURSE.how.machines.list, ...COURSE.how.desk?.list ?? []], inPlan = COURSE.plan.flatMap(part => part.chapters.map(chapter => chapter.folder));
  assert.deepEqual([...page.matchAll(/<p class="how-name"><strong>([^<]+)<\/strong>( <span class="how-planned">Planned<\/span>)?<\/p>/g)].map(([, name, planned]) => [name, Boolean(planned)]),
    machines.map(({name, chapter}) => { assert.ok(inPlan.includes(chapter), chapter); return [name, !COURSE.chapters.some(({folder}) => folder === chapter)]; }));
});
test('the home page has every chapter of the plan in order, and only a chapter with pages is a link', () => {
  const text = fs.readFileSync(path.join(out, 'index.html'), 'utf8'), planned = COURSE.plan.flatMap(part => part.chapters);
  const rows = [...text.slice(0, text.indexOf('</main>')).matchAll(/<li>(<a(?! [^>]*data-project)|<span class="home-planned">).*?<\/li>/g)].map(([row]) => [Number(/<\/span>(\d+)<\/span>/.exec(row)[1]), /data-chapter="([^"]+)"/.exec(row)?.[1] ?? /class="what">([^<]+)/.exec(row)[1], /Planned/.test(row)]);
  assert.deepEqual(rows, planned.map(({folder, title}, i) => { const live = COURSE.chapters.some(item => item.folder === folder); return [i + 1, live ? folder : title, !live]; }));
  assert.equal(text.match(/<details class="home-part"/g).length, COURSE.plan.length);
  // A project is the last row of its part, marked Optional, without a number.
  for (const {key, title, part} of COURSE.projects) {
    const parts = text.split('<details class="home-part"').slice(1), row = `<li><a href="${key}/" data-project="${key}"`;
    assert.match(parts[part], new RegExp(`${row}[^\\n]*<span class="n"></span> <span class="what">Project: ${title}</span> <span class="state" data-state>Optional</span></a></li>\\n</ol>`));
    assert.ok(fs.existsSync(path.join(out, key, 'index.html')));
  }
  assert.equal(text.match(/<details class="home-part" open>/g).length, 1);
  const data = JSON.parse(/<script type="application\/json" data-course>([^<]*)<\/script>/.exec(text)[1]);
  for (const {folder, lessons} of data) {
    const page = fs.readFileSync(path.join(out, folder, 'index.html'), 'utf8');
    assert.deepEqual(lessons.map(({key, folder}) => [key, `${folder}/`]), [...page.matchAll(/<li data-lesson="([^"]+)"><a href="([^"]+)">/g)].map(([, key, href]) => [key, href]));
  }
  assert.match(text, /<a href="\/">All courses<\/a><\/p>\n<\/main>/);
});
test('a wrong plan stops the build', () => {
  const chapter = folder => ({folder, title: 'A title', summary: 'One line.'}), live = [{folder: 'one'}];
  assert.throws(() => contents([{chapters: [chapter('two')]}], live), /one is not in plan/);
  assert.throws(() => contents([{chapters: [chapter('one'), chapter('one')]}], live), /twice/);
  assert.throws(() => contents([{chapters: [chapter('one'), {folder: 'three'}]}], live), /needs its title/);
});
test('course.json has the number of chapters for the home page of all courses', () => {
  const {total} = contents(COURSE.plan, COURSE.chapters), ready = COURSE.chapters.length;
  assert.deepEqual(JSON.parse(fs.readFileSync(path.join(out, 'course.json'), 'utf8')), {chapters: {ready, planned: total - ready}});
});
test('the part of Settings that saves the course has this course\'s words, and never speaks of Linux', () => {
  const all = {...defaultRuntimeText, ...wholeCourseText, ...saveWords, saved: saveWords.saved, status: {...defaultRuntimeText.status, ...saveWords.status}}, found = [];
  const look = (words, place) => { for (const [name, item] of Object.entries(words)) {
    if (typeof item === 'object') { look(item, `${place}${name}.`); continue; }
    if (/^set/.test(name)) continue;  // Add-ons: this runtime has none.
    const said = typeof item === 'function' ? String(item(2, 3, 4)) : item;
    if (/Linux|undefined|NaN/.test(said)) found.push(`${place}${name}: ${said}`);
  } };
  look(all, '');
  assert.deepEqual(found, []);
});
// While runtime.json pins no release the course is offline: the deploy publishes only the offline page,
// and the build has no list for saving and Manuals no runtime to name.
const offlineNow = !pinned().pin.runtimes.length && 'runtime.json pins no release, so the course is offline';
test('every page names its styles and scripts with one version, and the list for saving names every file', {skip: offlineNow}, () => {
  const marks = new Set();
  for (const name of files.filter(own)) {
    const rows = [...fs.readFileSync(name, 'utf8').matchAll(/<(?:link rel="stylesheet" href|script(?: type="module")? src)="([^"]+)"/g)];
    assert.ok(rows.length >= 7, name);
    for (const [, address] of rows) marks.add(/\?v=([0-9a-f]{12})$/.exec(address)?.[1]);
  }
  assert.equal(marks.size, 1);
  assert.ok(![...marks].includes(undefined));
  const list = readCourseFiles(JSON.parse(fs.readFileSync(path.join(out, 'course-files.json'))));
  assert.deepEqual(list.files.map(({path}) => path).sort(), files.map(name => path.relative(out, name)).filter(name => !['sw.js', 'course-files.json'].includes(name)).sort());
  // The worker keeps this course's files under the name that Settings uses.
  assert.match(fs.readFileSync(path.join(out, 'sw.js'), 'utf8'), /^self\.COURSE_ID = 'gpu-python-lab';\nimportScripts\('app\/shell\/course-worker\.js'\);\n$/);
});

// Manuals names the pinned runtime and links its interface at that tag, so a new pin moves it too.
test('Manuals names the pinned runtime', {skip: offlineNow}, async () => {
  const pin = JSON.parse(fs.readFileSync(new URL('../runtime.json', import.meta.url), 'utf8')).runtimes[0];
  const {REFERENCE} = await import('../content/manuals.mjs');
  const course = REFERENCE.manuals.find(manual => manual.name === 'This course');
  assert.equal(course.version, pin.tag.replace('runtime-gpu-', 'runtime-gpu '));
  assert.ok(course.docs.includes(`/blob/${pin.tag}/`), course.docs);
});
