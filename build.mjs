// SPDX-License-Identifier: MIT
// node build.mjs            writes the site to out/site
// node build.mjs offline    writes the one page that stands there while the course is offline
import {execFileSync} from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {offlinePage} from './layout.mjs';
import {fileURLToPath} from 'node:url';
import {COURSE} from './content/course.mjs';
import {chapterPage, contents, homePage, lessonPage} from './layout.mjs';

const root = path.dirname(fileURLToPath(import.meta.url));

// The committed pin, and the source block of the same release. Without a pin the block is not
// used, so emptying runtime.json is enough to take the course offline.
export function pinned(folder = root) {
  const pin = JSON.parse(fs.readFileSync(path.join(folder, 'runtime.json'))), file = path.join(folder, 'runtime-block.html');
  const block = fs.existsSync(file) ? fs.readFileSync(file, 'utf8') : '';
  const names = /data-runtime="([^"]+)"/.exec(block)?.[1], tag = pin.runtimes[0]?.tag;
  if (!tag) return {pin, block: ''};
  if (tag !== names) throw Error(`runtime.json pins ${tag}, but runtime-block.html is for ${names ?? 'nothing'}. README.md says how to fill in both.`);
  return {pin, block};
}
// The same two, from a release that was only built, not published: the output folder of
// runtime-gpu's tools/release/make.py.
export function rehearsal(release) {
  const report = JSON.parse(fs.readFileSync(path.join(release, 'report.json'))), folder = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-pin-'));
  const pin = {runtimes: [{repository: 'snowch-labs/runtime-gpu', tag: report.tag, commit: report.commit, inventory_sha256: report.inventory_sha256,
    runtime_url: `https://snowch-labs.github.io/runtime-gpu/${report.version}/`}]};
  const file = path.join(folder, 'runtime.json'), check = (...args) => execFileSync('python3', ['-B', 'runtime_pin.py', args[0], path.join(release, 'release'), ...args.slice(1)],
    {cwd: root, env: {...process.env, RUNTIME_PIN: file}, encoding: 'utf8'});
  fs.writeFileSync(file, JSON.stringify(pin));
  return {pin, block: check('block'), check, version: report.version, done: () => fs.rmSync(folder, {recursive: true, force: true})};
}

export function build(out, {pin, block} = pinned()) {
  fs.rmSync(out, {recursive: true, force: true});
  const write = (name, text) => {
    const file = path.join(out, name);
    fs.mkdirSync(path.dirname(file), {recursive: true});
    fs.writeFileSync(file, text);
  };
  const course = {...COURSE, block};
  fs.cpSync(path.join(root, 'src'), path.join(out, 'app'), {recursive: true});
  // The pages read the lessons' checks and pictures from the same files.
  fs.cpSync(path.join(root, 'content'), path.join(out, 'content'), {recursive: true, filter: name => !name.endsWith('.md')});
  write('runtime.json', JSON.stringify(pin, null, 2) + '\n');
  write('LICENSE.txt', fs.readFileSync(path.join(root, 'LICENSE')));
  write('index.html', homePage(course));
  // The home page of all courses shows this number.
  const ready = course.chapters.length;
  write('course.json', JSON.stringify({chapters: {ready, planned: contents(course.plan, course.chapters).total - ready}}) + '\n');
  for (const chapter of course.chapters) {
    write(`${chapter.folder}/index.html`, chapterPage(course, chapter));
    for (const unit of chapter.units) write(`${chapter.folder}/${unit.folder}/index.html`, lessonPage(course, chapter, unit));
  }
}

// GitHub Pages shows 404.html for every address that has no file.
export function offline(out) {
  fs.rmSync(out, {recursive: true, force: true});
  fs.mkdirSync(out, {recursive: true});
  for (const name of ['index.html', '404.html']) fs.writeFileSync(path.join(out, name), offlinePage(COURSE));
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  (process.argv[2] === 'offline' ? offline : build)(path.join(root, 'out/site'));
  console.log('out/site');
}
