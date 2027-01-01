// SPDX-License-Identifier: MIT
// The page's link to the simulated GPU. Nothing else knows where it is or how it answers.
// runtime.json names the released runtime, or none. The shared code runner owns the runtime: it
// starts it at the first run, shows the introduction with the warnings and the source links, and
// stops it when nobody uses it. One runtime serves every lesson of the window (app.mjs).
import {machineBackend} from './shell/backends.mjs';
import {defaultText, mountCodeRunner} from './shell/code-runner-host.mjs';
import {checkPin, openRuntimeFrame} from './shell/runtime-frame.mjs';
import {preferenceKeys} from './shell/code-runner-settings.mjs';
import {HELP, HELP_DOCS} from '../content/manuals.mjs';

const root = new URL('../', import.meta.url);
const TITLE = 'The simulated GPU that runs your programs', LIMIT = 20_000;
export const FILE = 'program.py';
let pin, runner, frame, early;

// The pinned runtime, or null when there is none yet.
export const available = () => pin ??= fetch(new URL('runtime.json', root), {cache: 'no-cache'})
  .then(reply => reply.ok ? reply.json() : null).then(data => checkPin(data, location.origin)).catch(() => null)
  // A file that did not arrive is asked for again the next time.
  .then(found => { if (!found) pin = null; return found; });

// None of these is about the learner's program. A program that fails is an answer, not a failure.
export const WORDS = {
  network: 'The simulated GPU did not arrive. Check your connection, and then try again.',
  'offline-missing': 'You are offline, and the simulated GPU is not on this device yet. Connect to the internet, and then try again.',
  'frame-load': 'The simulated GPU did not load. Check your connection, and then try again.',
  withdrawn: 'This version of the simulated GPU was withdrawn, so programs cannot run here now. You can still read the lessons.',
  damaged: 'The copy of the simulated GPU on this device is damaged. Open Settings and remove the files. The next run downloads the files again.',
  memory: 'This browser tab ran out of memory. Your program is kept. Close other tabs or apps, and then run the program again.',
  crash: 'The simulated GPU broke down. Your program is kept. Run the program again.',
  'not-started': 'The simulated GPU has stopped. Your program is kept. Run the program again.',
};
const OTHER = 'Something went wrong on this page, not in your program. Load the page again.';
// The words stand beside the program, where the learner can try again. So the shared
// dialog that offers to load the page again is not needed.
const plain = error => Object.assign(Error(WORDS[error.detail?.frameCode ?? error.code] ?? OTHER), {reload: false, cause: error});
const COMPILER = {
  'offline-missing': 'You are offline, and the compiler for a changed kernel is not on this device yet. Connect to the internet, and then run the program again.',
  network: 'The compiler for the changed kernel did not arrive. Check your connection, and then run the program again.',
  compiler: 'The compiler for the changed kernel stopped. Run the program again.',
};
// The error of a managed array that found no room in the runtime's memory.
export const ROOM = /cuMemAllocManaged[\s\S]*CUDA_ERROR_OUT_OF_MEMORY/, FULL = 300e6;
const READY = 'Getting the simulated GPU ready\u2026', BUILDING = 'Getting the compiler ready for your changed kernel\u2026';

// The runtime's start config. `course` is the name in the lessons for the settings of the runtime's modelled
// timeline (src/timeline.mjs). `docs` are the Manuals entries' own words for help() (content/manuals.mjs).
export const CONFIG = {moduleAliases: {course: 'gpu_model'}, ...(HELP ? {docs: HELP_DOCS} : {})};

// Made with the pinned runtime by tools/ready.mjs, so that the course's own kernels need no
// compiler. The runtime compiles any other kernel.
const readyMade = () => fetch(new URL('content/ready.json', root)).then(reply => reply.ok ? reply.json() : undefined).catch(() => undefined);

// A program that selects a GPU runs with two simulated GPUs, each with its own memory. Every other
// program sees one GPU, as before.
export const modeOf = source => /\bcuda\.select_device\(/.test(source) ? 'multi-cuda' : 'cuda';

// `open` gives the runtime's frame, connected.
export function machine(open, {ready = readyMade, warm = () => null} = {}) {
  let asked = false, running = false, quiet, frame, bytes = null, tell = () => {};
  const lost = [];
  async function start({stage, crash}) {
    tell = stage;
    frame = await open();
    quiet ??= frame.onEvent(({event, state, code}) => {
      if (event === 'network' && !running) tell(state === 'waiting' ? 'The network is slow. Still trying\u2026' : READY, 'starting');
      if (event === 'compiler' && state === 'starts' && lost.length) tell(BUILDING, 'running');
      if (event !== 'crash' || !running) return;
      running = false;
      // A run that is under way says by itself what went wrong.
      if (!lost.length) crash(Error(WORDS[code] ?? WORDS.crash));
    });
    asked = true;
    const reply = await frame.call('start', {ready: await ready(), config: CONFIG}, (done, all) => stage(`${READY} ${Math.min(99, Math.round(done / all * 100))}%`, 'starting'));
    bytes = reply.memory ?? null;
    running = true;
    // Started while the learner reads: a run that nobody sees makes the first real one quick.
    const source = warm();
    if (source) frame.call('prepare', {source}).catch(() => { /* The next run says why. */ });
  }
  return {
    memoryBytes: () => bytes,
    async boot(context) { try { await start(context); } catch (error) { throw plain(error); } },
    async exec({task}, context) {
      tell = context.stage;
      // With {counts: true} the runtime counts each line, when it can: see src/counts.mjs. With {cycles: true}
      // it runs in the timing model, which is slower: see src/cycles.mjs. With {timeline: true} the runtime
      // works out the modelled timeline: see src/timeline.mjs.
      const ask = async (source, {counts = false, cycles = false, timeline = false} = {}) => {
        if (!running) await start(context);
        lost.push(1);
        try {
          const counting = counts, request = {source, filename: FILE, limit: LIMIT, mode: modeOf(source), ...(counting ? {counts: true} : {}), ...(cycles ? {cycles: true} : {}), ...(timeline ? {timeline: true} : {})};
          let reply = await frame.call('run', request);
          // Managed memory needs room that the runtime takes at the first managed array, below a fixed
          // address. After many runs in one window the runtime's memory has grown past it. A fresh start
          // gives the room back, so the program runs once more after one. The learner sees only the wait.
          // A tab that uses little memory has the room: there a program asked for too much itself.
          if (reply.programError && ROOM.test(reply.error ?? '') && !(reply.memory < FULL)) {
            running = false;
            await frame.call('stop').catch(() => { /* It has ended already. */ });
            await start(context);
            reply = await frame.call('run', request);
          }
          if (reply.memory) bytes = reply.memory;
          // Python cannot be interrupted, so a program that ran too long took the runtime with it.
          if (reply.ended) running = false;
          const timed = cycles ? (reply.launchReport?.launches ?? []).map(launch => launch.cycles).filter(Boolean) : [];
          const launches = counting ? (reply.launchReport?.launches ?? []).map(launch => launch.counts).filter(Boolean) : [];
          return {output: reply.stdout ?? '', error: reply.programError ? reply.error ?? 'The program failed.' : '', late: Boolean(reply.timeout), counts: launches, cycles: timed,
            ...(timeline ? {timeline: reply.timelineReport, copies: reply.copyReport, disk: reply.diskReport} : {})};
        } catch (error) {
          const words = COMPILER[error.detail?.frameCode ?? error.code];
          if (words && running) return {output: '', error: '', problem: words};
          throw error;
        } finally { lost.pop(); }
      };
      try { return {outcome: await task(ask)}; } catch (error) { throw plain(error); }
    },
    async destroy() {
      quiet?.();
      running = false;
      if (asked) await frame.call('stop').catch(() => { /* It has ended already. */ });
    },
  };
}
// The page's one frame. Opening it starts nothing.
export const openFrame = async () => { const {runtime_url} = await available(); return frame ??= openRuntimeFrame(runtime_url, {title: TITLE}); };
// The frame for a run, connected. One that was opened early may hang, because the connection was
// bad at that time. The learner does not wait for it: the run drops it and opens a fresh one.
const PATIENCE = 3500;
async function connect() {
  const opened = await openFrame(), first = opened === early;
  early = null;
  if (first && !opened.isReady) {
    const over = Symbol(), state = await Promise.race([opened.ready.catch(() => {}), new Promise(done => setTimeout(done, PATIENCE, over))]);
    if (state === over) {
      frame = opened.another();
      frame.frame.title = TITLE;
      opened.close();
    }
  }
  await frame.retry();
  return frame;
}

// What each source file of the runtime is, by the start of its name.
const SOURCES = {'runtime-gpu-source': 'The runtime\u2019s own source', 'BUILD.md': 'How to build the runtime', 'linked-objects': 'What each program file is made of',
  'gpgpu-sim-files-removed.txt': 'The files taken out of GPGPU-Sim', 'numba-files-removed.txt': 'The files taken out of Numba',
  'gpgpu-sim': 'Source of the simulated GPU', numba: 'Source of Numba', numpy: 'Source of NumPy', llvmlite: 'Source of llvmlite, which Numba uses', llvm: 'Source of the compiler',
  cpython: 'Source of Python', pyodide: 'Source of Pyodide, which runs Python in a browser', hiwire: 'Source of hiwire, a part of Pyodide', libffi: 'Source of libffi, a part of Pyodide',
  'gcc-and-glibc': 'Source of the parts of GCC and glibc in the library for Linux', zlib: 'Source of zlib', bzip2: 'Source of bzip2', 'emscripten-4': 'Source of the compiler for the simulated GPU', emscripten: 'Source of the compiler for Pyodide'};
export const label = file => SOURCES[Object.keys(SOURCES).find(start => file.startsWith(start))];
export const labels = () => Object.fromEntries([...document.querySelectorAll('.source-files a')].map(link => link.textContent.trim()).filter(label).map(file => [file, label(file)]));

export const NAMES = {appId: 'gpu-python-lab', introVersion: 1};
// The learner has closed the introduction, which holds the warnings.
export const introduced = () => { try { return localStorage.getItem(preferenceKeys(NAMES).intro) === '1'; } catch { return false; } };
// Stops the runtime, on a page that has one.
export const release = () => runner?.release();
// Nothing at all is fetched until the learner has closed the introduction.
function openEarly() {
  if (!introduced()) return;
  const quiet = globalThis.requestIdleCallback ?? (act => setTimeout(act, 200));
  // A frame that does not come is opened again at the first run, which then says why.
  quiet(() => openFrame().then(opened => early = opened).catch(() => {}));
}
// Starts the simulated GPU while the learner still reads, once in a window. A run that comes
// meanwhile waits for it. After a failure, or when the learner stopped it, only Run starts it.
// The start is quiet (shared's "Start while the learner reads"): a failure opens no dialog, and the
// next Run tries again and says why. With Save-Data on, nothing starts before Run.
let first = null;
export function warmUp(source) {
  if (!introduced() || !runner || runner.boots || runner.busy || navigator.connection?.saveData) return;
  first = source;
  runner.start({quiet: true});
}

const AGAIN = 'Run starts the simulated GPU again.';
// Puts Code runner in the header, once in a window. Raise introVersion when the introduction says
// something new that everyone must see.
export function mountRunner() {
  if (runner) return;
  runner = mountCodeRunner({
    ...NAMES, headerTargets: ['header .header-actions'], timeoutMs: 360_000, sources: {labels: labels()}, editorSelector: '#program',
    createBackend: machineBackend(() => machine(connect, {warm: () => { const source = first; first = null; return source; }}), {stages: {booting: READY, running: 'Your program is running\u2026'}}),
    text: {
      recoveryPlace: 'lesson',
      memoryLabel: 'Memory in use', timeLabel: 'Last successful run',
      measureNote: 'The memory is that of Python and the simulated GPU, without the rest of the browser tab. The time is from Run to the result. It says nothing about the speed of a real GPU.',
      timeoutHelp: 'The simulated GPU stops after this time without a run, and frees its memory. Your choice is saved in this browser.',
      stopNote: 'Your programs are kept.',
      introPurpose: 'Python and a simulated GPU run your programs, inside this page. This part is called the guest. The guest uses the processor and memory of your device, not its graphics card. The first run downloads about 15 MB.',
      introPolicy: name => `The guest stays ready when you go to another lesson, and stops after <span data-intro-minutes></span> minutes without a run. Use <strong>${name}</strong> in the header to change the time, or to stop the guest sooner. Your programs are kept.`,
      introStatus: {
        ...defaultText.introStatus,
        preparing: () => 'The simulated GPU is getting ready. Your program does not run yet.',
        starting: 'The simulated GPU is getting ready. Then your program starts.',
        building: 'Your program is getting ready to run.',
        running: 'Your program is running.',
        done: 'Your program ran to its end. Go back to the lesson to see what it printed.',
        'program-failed': 'Your program stopped with an error. Go back to the lesson to read the error message.',
        'run-failed': 'The run ended with an error. Go back to the lesson to read the error message.',
        stopped: 'The run was stopped. Your program is kept. Go back to the lesson to run the program again.',
        prepared: 'The simulated GPU is ready. Go back to the lesson, and then choose Run.',
      },
    },
    messages: {
      idle: 'The simulated GPU starts by itself when you choose Run.',
      startFailed: error => error, waiting: READY,
      idleStopped: minutes => `The simulated GPU stopped after ${minutes} minutes without a run. Your programs are kept.`,
      released: `The simulated GPU has stopped, and its memory is free. ${AGAIN}`,
      runStopped: `You stopped the program, and the simulated GPU with it. Your program is kept. ${AGAIN}`,
      failed: `The simulated GPU stopped. ${AGAIN}`,
      prepared: () => 'Ready to run your programs.', ready: 'Ready for another run.',
      crashed: `The simulated GPU stopped. ${AGAIN}`, crashError: WORDS.crash,
      timeLimit: 'The simulated GPU stopped because it did not answer.',
      timedOut: () => 'The simulated GPU did not answer, so it was stopped. Your program is kept. Try again.',
      startTimedOut: () => 'The simulated GPU did not get ready in time. Your program is kept. Try again.',
      cannotStart: `The simulated GPU could not start. ${AGAIN}`,
    },
  });
  // The panel can start the runtime too, and it covers most of a phone.
  const more = document.createElement('p'), link = document.createElement('a');
  more.className = 'runner-setting-note runner-sources';
  link.href = '#source-and-licences';
  link.textContent = 'Source and licences';
  more.append(link);
  document.getElementById('code-runner-dialog').append(more);
  openEarly();
}

// Runs task(ask) on the simulated GPU, which starts if it has to. ask(source) runs one program
// and gives {output, error, late, problem}. The task returns how the program ended, in the shared
// code runner's words. tell(words) hears how far it is. `client` is who asks: see leave().
export const work = (client, task, tell) => new Promise((done, fail) => runner.execute(client, '', {type: 'run', task}, reply => {
  if (reply.cancelled) fail(Object.assign(Error(reply.stage), {stopped: true}));
  else if (reply.stage) tell(reply.stage);
  else if (reply.error) fail(Error(reply.error));
  else { done(); tidy(); }
}));
// Ends the client's own program. Python cannot be interrupted, so the simulated GPU ends too.
export const leave = client => runner?.detach(client);
let tidied = false;
function tidy() {
  if (tidied) return;
  tidied = true;
  import('./kept.mjs').then(({tidyKept}) => tidyKept()).catch(() => { tidied = false; });
}
