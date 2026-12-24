// SPDX-License-Identifier: MIT
// The part of Settings about the runtime's files that this browser keeps after a run: how
// large they are, a way to remove them, and a way to keep nothing. It is the shared panel.
// Its button to save everything for offline use is not shown (gpu.css), because the
// lessons themselves need a connection.
import {mountRuntimeOffline} from './shell/runtime-offline.mjs';
import {NAMES, available, introduced, labels, openFrame, release} from './machine.mjs';

// Whether every file was here when the panel last looked. Some may still be on their way. One
// may be missing: sw.js, which is small, and which the browser keeps in its own way.
let panel;
const whole = ({kept, total} = panel.state.usage) => total && total.files - kept.files <= 1 && total.bytes - kept.bytes < 5e4;
const FIRST = 'After your first run, this browser keeps the files that run your programs. After that you can see those files here, and remove the files.';
const text = {
  title: 'Files that run your programs',
  saved: {
    none: 'Every program needs these files. The files that are not on this device are downloaded when a program runs.',
    partial: 'Some of the files are saved on this device. The other files are downloaded when a program runs.',
    complete: 'All the files are saved on this device.',
  },
  reading: 'Looking for the files on this device\u2026',
  unread: 'The files on this device could not be read.',
  damaged: 'Some of the files on this device are damaged. Remove the files. The next run downloads the files again.',
  wasSaved: 'The files that run your programs are on this device.',
  canSave: 'Your browser keeps these files after a run, so that programs start sooner next time.',
  cannotSave: 'Your browser blocks storage for this site, so the files are downloaded again for each visit.',
  look: 'Show details', lookSave: 'Show details',
  sizeUnknown: '', sizeMissing: '', siteReading: '',
  siteUnread: 'The site did not say whether this version can still be used.',
  siteUnreachable: 'The site could not be reached.',
  keep: 'Keep the files, so that programs start sooner next time',
  kept: bytes => `Kept on this device: ${size(bytes)}.${whole() && !panel.state.damaged && !panel.state.bad ? ' Your next run uses these files.' : ''}`,
  onDevice: bytes => `On this device: ${size(bytes)}.`,
  verifyKept: 'Check the files', verify: 'Check the files',
  verifiedKept: 'Every file was checked and is undamaged.', verified: 'Every file was checked and is undamaged.',
  verifyKeptFailed: count => `Damaged files: ${count}. Remove the files. The next run downloads the files again.`,
  verifyFailed: (missing, damaged) => `Missing or damaged files: ${missing + damaged}. Remove the files. The next run downloads the files again.`,
  verifyNothing: 'There are no files on this device to check.',
  remove: 'Remove the files', removeKept: 'Remove the files',
  removeQuestion: ask, removeKeptQuestion: ask,
  cancelRemove: 'Leave the files here',
  actionFailed: 'The browser could not do what you chose. Try again.',
  removed: 'The files were removed.', removedKept: 'The files were removed.',
  clearing: 'Clearing this site\u2019s data in the browser removes these files too, and also your programs and your progress.',
  othersTitle: 'Files of other versions',
  other: (version, bytes, files) => `Version ${version}: ${bytes === null ? `${files} files` : size(bytes)}. This course does not use version ${version}. Other courses on this site may use that version.`,
  otherRelease: version => `Source files and release page of version ${version}`,
  otherNotices: version => `Notices and licences of version ${version}`,
  otherRemove: version => `Remove version ${version}`,
  otherQuestion: version => `Remove version ${version} from this device? Other courses on this site that use version ${version} will download those files again.`,
  otherRemoved: version => `Version ${version} was removed from this device.`,
  status: {
    withdrawn: () => 'This version was withdrawn, so programs cannot run here now.',
    warn: state => `This version is ${state}, but it still runs.`,
    noSave: '', update: 'This course uses a newer version now.',
  },
};
function size(bytes) { return bytes < 1e5 ? 'less than 0.1 MB' : `${(bytes / 1e6).toFixed(1)} MB`; }
function ask() { return 'Remove these files from this device? A program that runs stops first. Your programs and your progress are kept. The next run downloads the files again.'; }

// The shell's own message for a frame that does not load speaks of Linux. An error with a code that
// the shell does not know keeps its message.
async function frame() {
  try {
    const opened = await openFrame();
    if (!opened.isReady) await opened.retry();
    return opened;
  } catch {
    throw Object.assign(Error('The details could not be loaded. Check your connection, then try again.'), {code: 'course-frame'});
  }
}

let shown = false;
export async function showKept() {
  const words = document.querySelector('#course-status p'), pin = await available();
  if (shown || !pin) return;
  // Before the introduction nothing of the runtime is fetched, not even to look. Then nothing
  // is kept either, unless the browser forgot only that the introduction was closed.
  if (!introduced() && !(await caches.keys()).some(name => name.includes(new URL(pin.runtime_url).pathname))) {
    if (!words.textContent.endsWith(FIRST)) words.append(` ${FIRST}`);
    return;
  }
  if (shown) return;
  shown = true;
  words.textContent = words.textContent.replace(` ${FIRST}`, '');
  panel = mountRuntimeOffline({runtime: frame, label: pin.tag.replace(/-(v\d)/, ' $1'), appId: NAMES.appId, stop: release, labels: labels(), text,
    report: document.querySelector('a[href$="#report-a-concern"]')?.href});
  for (const id of ['runtime-save', 'runtime-size', 'runtime-sets-left']) document.getElementById(id).classList.add('not-offered');
  // The browser goes on keeping files for some seconds after a run. The size follows while Settings is open
  // and the learner has asked for the details. A refresh before that would open the details.
  const settings = document.getElementById('app-status-dialog'), folder = new URL(pin.runtime_url).pathname;
  let last = 0;
  setInterval(async () => {
    if (!settings.open || panel.section.hasAttribute('data-unasked')) return;
    const name = (await caches.keys()).find(item => item.includes(folder)), files = name ? (await (await caches.open(name)).keys()).length : 0;
    if (files > last && files !== panel.state.usage?.kept.files) panel.refresh();
    last = files;
  }, 1000);
}

// A program has run with the files of this version, so the files of older versions can go. No
// learner has to remove them. Only files that nobody saved go (shell/runtime-offline.mjs).
export async function tidyKept() {
  await showKept();
  await panel?.tidy();
}
