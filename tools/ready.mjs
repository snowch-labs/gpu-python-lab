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
// Programs that the page runs with counts compile with line numbers, into other kernels: a lesson's
// example, and the programs of a project step that shows counts.
export const counted = [...units.filter(unit => unit.counts).map(({program}) => program),
  ...COURSE.projects.flatMap(({steps}) => steps.filter(step => step.counts).flatMap(({program, answer}) => [program, answer]))];
// A program to mend may stop with an error, as the learner first sees it. The others may not.
const faulty = units.map(({fix}) => fix.program).filter(source => !units.some(({program, fix, kind}) => (kind !== 'task' && source === program) || source === solved(fix)));
const browser = await chromium.launch(process.env.CHROMIUM ? {executablePath: process.env.CHROMIUM} : {}), page = await browser.newPage();
await page.goto(process.argv[2]);
const entries = await page.evaluate(async ([programs, faulty, counted]) => {
  const {available, modeOf} = await import(new URL('app/machine.mjs', document.baseURI)), {openRuntimeFrame} = await import(new URL('app/shell/runtime-frame.mjs', document.baseURI));
  const frame = openRuntimeFrame((await available()).runtime_url, {title: 'Runtime'});
  await frame.ready;
  // The name of the timeline's settings in the lessons, as src/machine.mjs gives it.
  const begin = () => frame.call('start', {compiler: 'early', config: {moduleAliases: {course: 'gpu_model'}}});
  await begin();
  const all = {};
  const runs = [...[...new Set(programs)].map(source => [source, false]), ...[...new Set(counted)].map(source => [source, true])];
  for (const [source, counts] of runs) {
    const asked = {source, filename: 'program.py', entries: true, mode: modeOf(source), ...(counts ? {counts} : {})};
    let reply = await frame.call('run', asked);
    // A managed array that finds no room after many runs gets it after a fresh start, as on the page (src/machine.mjs).
    if (reply.programError && /cuMemAllocManaged[\s\S]*CUDA_ERROR_OUT_OF_MEMORY/.test(reply.error ?? '')) {
      await frame.call('stop').catch(() => {});
      await begin();
      reply = await frame.call('run', asked);
    }
    if (reply.programError && !faulty.includes(source)) throw Error(reply.error);
    Object.assign(all, reply.entries ?? {});
  }
  return all;
}, [programs, faulty, counted]);
await browser.close();
const file = new URL('../content/ready.json', import.meta.url);
fs.writeFileSync(file, JSON.stringify(entries, Object.keys(entries).sort(), 1) + '\n');
console.log(Object.keys(entries).length, 'kernels', fs.statSync(file).size, 'bytes');
