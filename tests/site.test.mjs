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

// The home page, and for each chapter its own page and one for each unit.
const PAGES = COURSE.chapters.reduce((sum, chapter) => sum + 1 + chapter.units.length, 1);
const out = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-site-test-'));
build(out);
const files = fs.readdirSync(out, {recursive: true, withFileTypes: true}).filter(item => item.isFile()).map(item => path.join(item.parentPath, item.name));
test.after(() => fs.rmSync(out, {recursive: true, force: true}));

test('no runtime file is in the site or the repository', () => {
  const root = new URL('..', import.meta.url).pathname;
  const kept = fs.readdirSync(root, {recursive: true}).filter(name => !/^(out|\.work|\.git|node_modules)(\/|$)/.test(name));
  for (const name of [...files, ...kept]) assert.ok(!/\.(wasm|gz|zip|whl|bin|o)$|(^|\/)worker\.mjs$/.test(name), name);
});
test('every page says that programs cannot run yet, and asks nothing of other sites', () => {
  const pages = files.filter(name => name.endsWith('.html'));
  assert.equal(pages.length, PAGES);
  for (const name of pages) {
    const text = fs.readFileSync(name, 'utf8');
    assert.match(text, /[Pp]rograms cannot run here yet/, name);
    for (const [, address] of text.matchAll(/(?:src|<link[^>]*href)="([^"]+)"/g)) assert.ok(!/^(https?:)?\/\//.test(address), address);
    assert.ok(!/ style="|<style|onclick=/.test(text), name);
  }
});
test('every page has its own Source and licences: the two warnings first, then who made it, then the runtime\'s block', () => {
  const site = path.join(out, 'pinned'), block = '<div data-runtime="a-release">The files of a release</div>\n';
  build(site, {pin: {runtimes: [{tag: 'a-release'}]}, block});
  const pages = fs.readdirSync(site, {recursive: true}).filter(name => name.endsWith('.html'));
  assert.equal(pages.length, PAGES);
  for (const name of pages) {
    const text = fs.readFileSync(path.join(site, name), 'utf8'), [section] = /(?<=<section id="source-and-licences"[^>]*>\n)[^]*?(?=<\/section>)/.exec(text) ?? [''];
    assert.match(section, /^<p>Use trusted code only\. Keep secrets out of the guest\b/, name);
    assert.match(section, /NVIDIA did not make, sponsor or endorse it\./, name);
    assert.ok(section.includes(block), name);
    // The link stands beside Run, on each page that has the button, and not in the header.
    assert.equal(/<div class="controls">(?:(?!<\/div>)[^])* data-run[ >](?:(?!<\/div>)[^])*<\/button><a class="source-link" href="#source-and-licences"[^>]*>Source and licences<\/a><\/div>/.test(text), / data-run[ >]/.test(text), name);
    assert.doesNotMatch(/<header[^]*<\/header>/.exec(text)[0], /source-and-licences/, name);
  }
});
test('the names of others stand only in plain text', () => {
  // The course, its address, its files and its header carry its own name.
  for (const name of files) assert.doesNotMatch(path.relative(out, name), /nvidia|cuda/i);
  for (const name of files.filter(name => name.endsWith('.html'))) for (const [part] of fs.readFileSync(name, 'utf8').matchAll(/<title>.*?<\/title>|<h1.*?<\/h1>|<header[^]*?<\/header>/g)) assert.doesNotMatch(part, /nvidia|cuda/i, name);
  assert.match(fs.readFileSync(path.join(out, 'index.html'), 'utf8'), /<main[^]*NVIDIA did not make, sponsor or endorse it[^]*<\/main>/);
});
test('with an empty pin the course goes offline: one page, at every address, that needs no other file', () => {
  const folder = path.join(out, 'offline');
  offline(folder);
  assert.deepEqual(fs.readdirSync(folder).sort(), ['404.html', 'index.html']);
  const [missing, text] = ['404.html', 'index.html'].map(name => fs.readFileSync(path.join(folder, name), 'utf8'));
  assert.equal(missing, text);
  assert.match(text, /<h1>GPU Programming in Python is not available now<\/h1>/);
  assert.ok(!/<script|<link| src=|href="(?!https:)/.test(text));
  // Emptying runtime.json is enough. The block of the last release may still be there.
  fs.writeFileSync(path.join(folder, 'runtime.json'), '{"runtimes": []}');
  fs.writeFileSync(path.join(folder, 'runtime-block.html'), '<div data-runtime="a-release"></div>');
  assert.deepEqual(pinned(folder), {pin: {runtimes: []}, block: ''});
  fs.writeFileSync(path.join(folder, 'runtime.json'), '{"runtimes": [{"tag": "another"}]}');
  assert.throws(() => pinned(folder), /pins another, but runtime-block\.html is for a-release/);
});
const release = process.env.GPU_RELEASE;
test('with a release pinned, the pages pass the runtime release contract', {skip: !release && 'GPU_RELEASE is not set'}, () => {
  const trial = rehearsal(release), site = new URL('../out/site', import.meta.url).pathname;
  build(site, trial);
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
  } finally { build(site); trial.done(); }
});
test('the home page has every chapter of the plan in order, and only a chapter with pages is a link', () => {
  const text = fs.readFileSync(path.join(out, 'index.html'), 'utf8'), planned = COURSE.plan.flatMap(part => part.chapters);
  const rows = [...text.slice(0, text.indexOf('</main>')).matchAll(/<li>(<a|<span class="home-planned">).*?<\/li>/g)].map(([row]) => [Number(/<\/span>(\d+)<\/span>/.exec(row)[1]), /data-chapter="([^"]+)"/.exec(row)?.[1] ?? /class="what">([^<]+)/.exec(row)[1], /Planned/.test(row)]);
  assert.deepEqual(rows, planned.map(({folder, title}, i) => { const live = COURSE.chapters.some(item => item.folder === folder); return [i + 1, live ? folder : title, !live]; }));
  assert.equal(text.match(/<details class="home-part"/g).length, COURSE.plan.length);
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
