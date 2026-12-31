// SPDX-License-Identifier: MIT
// The Manuals panel and the manual set in manuals/. CI also runs shared's platform/manuals/check.py on the set
// (verify.yml), which checks each page's notice, licence text, source and its rows in NOTICE.md and LICENCES.md.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import {REFERENCE} from '../content/manuals.mjs';

const set = new URL('../manuals/', import.meta.url), read = name => fs.readFileSync(new URL(name, set), 'utf8');
const index = JSON.parse(read('index.json')), pages = new Map(index.pages.map(page => [page.id, page]));

test('each entry with a page names a page of the set, and a part that the page has', () => {
  const named = REFERENCE.calls.filter(call => call.page);
  assert.ok(named.length >= 20, `${named.length} entries open a page`);
  for (const call of named) {
    assert.ok(pages.has(call.page), `${call.id}: ${call.page}`);
    if (call.anchor) assert.ok(read(pages.get(call.page).file).includes(` id="${call.anchor}"`), `${call.id}: ${call.page}#${call.anchor}`);
    assert.equal(call.docs, undefined, `${call.id}: a page here leaves its link out`);
  }
});
test('every page of the set is opened by an entry', () => {
  const used = new Set(REFERENCE.calls.map(call => call.page));
  for (const id of pages.keys()) assert.ok(used.has(id), id);
});
test('NVIDIA\'s documentation and Numba\'s kernel and host pages stay links', () => {
  for (const call of REFERENCE.calls) if (call.docs) assert.doesNotMatch(call.docs, /nvidia\.com/, call.id);
  assert.ok(REFERENCE.calls.filter(call => call.docs?.includes('/cuda-reference/kernel.html#')).length >= 12);
  assert.ok(!REFERENCE.calls.some(call => call.docs?.includes('intrinsics.html')), 'Numba has no intrinsics.html');
  // host.html is left out too: it needs Numba's driver.py, whose docstrings follow NVIDIA's text in places.
  assert.equal(REFERENCE.calls.filter(call => call.docs?.includes('/cuda-reference/host.html')).length, 9);
  assert.ok(!pages.has('numba-host'));
  const served = Object.keys(JSON.parse(read('checksums.json')).sha256);
  // The sources only host.html used are gone with it.
  for (const name of ['cuda-reference/host.rst', 'cuda_compilation.rst', 'envvars.rst', 'cuda/compiler.py',
    'cudadrv/devices.py', 'cudadrv/driver.py', 'cudadrv/runtime.py', 'cuda/device_init.py']) {
    assert.ok(!served.some(file => file.endsWith(name)), `${name} is not served`);
  }
  assert.match(read('LICENCES.md'), /kernel\.html/);
});
