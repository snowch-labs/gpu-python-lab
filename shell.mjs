// SPDX-License-Identifier: MIT
// The shared project's files in src/shell/: the header, Settings, the code runner and
// its first-start introduction, and the way to the runtime's frame. They are copied
// unchanged from one revision, which shell.json names.
//
//   node shell.mjs import REVISION [CLONE]   takes the files of another revision
//   node shell.mjs check [CLONE]             they are still that revision's files
//
// CLONE is a clone of course-and-lab-shared. Without one, import fetches the revision
// from GitHub, and check compares with shell.json only.
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const root = path.dirname(fileURLToPath(import.meta.url)), folder = path.join(root, 'src/shell'), pin = path.join(root, 'shell.json');
const SHARED = 'https://github.com/snowch-labs/course-and-lab-shared', FROM = 'platform/shell/src/';
const FILES = ['app-status.css', 'backends.mjs', 'chapter-end.mjs', 'code-runner-host.mjs', 'code-runner-settings.mjs', 'code-runner.css', 'code-runner.mjs', 'course-copy.mjs', 'course-files.mjs', 'course-parts.css', 'course-reset.mjs', 'course-worker.js', 'header-controls.LICENSE.txt',
  'header-controls.mjs', 'lesson-start.mjs', 'manual-reader.css', 'manual-reader.mjs', 'manuals.css', 'manuals.mjs', 'runtime-frame.mjs', 'runtime-offline.mjs', 'runtime-recovery.css', 'runtime-recovery.mjs', 'settings-choice.mjs', 'work-file.mjs'];
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const git = (clone, ...args) => execFileSync('git', ['-C', clone, ...args], {maxBuffer: 1 << 26});
const stop = message => { console.error('Stopped: ' + message); process.exit(1); };
const readme = revision => `These files are copied unchanged from ${SHARED},
folder ${FROM.slice(0, -1)}, at revision ${revision}.
"node shell.mjs import" writes this folder. Do not change a file here.

They are under the MIT licence, as the course is. header-controls.mjs also holds
icons from Material Symbols Rounded, (c) Google, under the Apache License 2.0. Its
text is header-controls.LICENSE.txt.
`;

const [command, ...args] = process.argv.slice(2);
if (command === 'import' && /^[0-9a-f]{40}$/.test(args[0] ?? '')) {
  const revision = args[0], own = args[1] ? null : fs.mkdtempSync(path.join(os.tmpdir(), 'shell-')), clone = args[1] ?? own;
  if (own) { git(own, 'init', '-q'); git(own, 'fetch', '-q', '--depth', '1', SHARED, revision); }
  const files = Object.fromEntries(FILES.map(name => [name, git(clone, 'show', `${revision}:${FROM}${name}`)]));
  if (own) fs.rmSync(own, {recursive: true, force: true});
  // A module that asks for a file outside the list would leave the pages broken.
  for (const [name, bytes] of Object.entries(files)) for (const [, needed] of name.endsWith('.mjs') ? String(bytes).matchAll(/^(?:import|export)\b[^;]*?from\s*['"]\.\/([^'"]+)['"]/gm) : [])
    if (!FILES.includes(needed)) stop(`${name} needs ${needed}. Add it to FILES in shell.mjs.`);
  fs.rmSync(folder, {recursive: true, force: true});
  fs.mkdirSync(folder);
  for (const [name, bytes] of Object.entries(files)) fs.writeFileSync(path.join(folder, name), bytes);
  fs.writeFileSync(path.join(folder, 'README.txt'), readme(revision));
  fs.writeFileSync(pin, JSON.stringify({revision, files: Object.fromEntries(FILES.map(name => [name, hash(files[name])]))}, null, 2) + '\n');
  console.log(`src/shell/ holds ${FILES.length} files of ${revision}`);
} else if (command === 'check') {
  const {revision, files} = JSON.parse(fs.readFileSync(pin));
  const held = fs.readdirSync(folder).sort().join(), expected = [...Object.keys(files), 'README.txt'].sort().join();
  if (held !== expected || Object.keys(files).join() !== FILES.join()) stop('src/shell/ does not hold the files that shell.json lists');
  if (fs.readFileSync(path.join(folder, 'README.txt'), 'utf8') !== readme(revision)) stop('src/shell/README.txt was changed');
  for (const [name, sum] of Object.entries(files)) {
    if (hash(fs.readFileSync(path.join(folder, name))) !== sum) stop(`src/shell/${name} was changed`);
    if (args[0] && hash(git(args[0], 'show', `${revision}:${FROM}${name}`)) !== sum) stop(`src/shell/${name} is not the file of ${revision}`);
  }
  console.log(`src/shell/ holds the files of ${revision}`);
} else stop('use "import REVISION [CLONE]" or "check [CLONE]"');
