// SPDX-License-Identifier: MIT
// node tools/ready.mjs ADDRESS: runs every program of the course in the pinned runtime and writes
// content/ready.json, the compiled form of their kernels. With it a learner sees the first result
// before the compiler has loaded. Run it again for each version of the runtime and after each
// change of a kernel: README.md says how. ADDRESS is the site that serve.mjs shows.
import fs from 'node:fs';
import {createRequire} from 'node:module';
import {COURSE} from '../content/course.mjs';
import {solved} from '../src/answer.mjs';

const {chromium} = createRequire(import.meta.url)('playwright');
const units = COURSE.chapters.flatMap(chapter => chapter.units);
export const programs = [...units.flatMap(({program, fix}) => [program, fix.program, solved(fix)]), ...COURSE.projects.flatMap(({steps}) => steps.flatMap(({program, answer}) => [program, answer]))];
// A program to mend may stop with an error, as the learner first sees it. The others may not.
const faulty = units.map(({fix}) => fix.program).filter(source => !units.some(({program, fix, kind}) => (kind !== 'task' && source === program) || source === solved(fix)));
const browser = await chromium.launch(process.env.CHROMIUM ? {executablePath: process.env.CHROMIUM} : {}), page = await browser.newPage();
await page.goto(process.argv[2]);
const entries = await page.evaluate(async ([programs, faulty]) => {
  const {available, modeOf} = await import(new URL('app/machine.mjs', document.baseURI)), {openRuntimeFrame} = await import(new URL('app/shell/runtime-frame.mjs', document.baseURI));
  const frame = openRuntimeFrame((await available()).runtime_url, {title: 'Runtime'});
  await frame.ready;
  await frame.call('start', {compiler: 'early'});
  const all = {};
  for (const source of [...new Set(programs)]) {
    const reply = await frame.call('run', {source, filename: 'program.py', entries: true, mode: modeOf(source)});
    if (reply.programError && !faulty.includes(source)) throw Error(reply.error);
    Object.assign(all, reply.entries ?? {});
  }
  return all;
}, [programs, faulty]);
await browser.close();
const file = new URL('../content/ready.json', import.meta.url);
fs.writeFileSync(file, JSON.stringify(entries, Object.keys(entries).sort(), 1) + '\n');
console.log(Object.keys(entries).length, 'kernels', fs.statSync(file).size, 'bytes');
