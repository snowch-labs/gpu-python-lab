// SPDX-License-Identifier: MIT
// The course without a connection: a learner saves the course in Settings, and then the
// server is gone. Every page opens, also one never seen, and a program runs. Work goes to
// a file and comes back.
//   GPU_RELEASE=DIR node tests/offline.cjs    DIR is as in serve.mjs. BROWSER=firefox or webkit
//   HOSTED=ADDRESS node tests/offline.cjs    the published site. The browser is offline instead of the server
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {spawn} = require('node:child_process');
const playwright = require('playwright');

const root = path.dirname(__dirname), release = process.env.GPU_RELEASE, hosted = process.env.HOSTED, ENGINE = process.env.BROWSER ?? 'chromium', shots = process.env.SHOTS;
const PORT = Number(process.env.PORT ?? 8381);
(async () => {
  if (!release && !hosted) throw Error('GPU_RELEASE is not set');
  const server = hosted ? null : spawn(process.execPath, [path.join(root, 'serve.mjs'), '--port', String(PORT), '--release', release], {stdio: ['ignore', 'pipe', 'inherit']});
  if (server) await new Promise((done, fail) => { server.stdout.once('data', done); server.once('exit', code => fail(Error(`serve.mjs ended: ${code}`))); });
  const course = hosted ?? `http://127.0.0.1:${PORT}/gpu-python-lab/`;
  const browser = await playwright[ENGINE].launch(ENGINE === 'chromium' ? {executablePath: process.env.CHROMIUM || undefined, args: ['--no-sandbox']}
    : ENGINE === 'firefox' ? {firefoxUserPrefs: {'dom.storageManager.prompt.testing': true, 'dom.storageManager.prompt.testing.allow': true}} : {});
  try {
    const context = await browser.newContext({viewport: {width: 390, height: 740}, reducedMotion: 'reduce'}), errors = [];
    // WebKit reports a request that failed here too, also one that the course handles.
    context.on('page', page => page.on('pageerror', error => { if (!/access control checks/.test(error)) errors.push(String(error)); }));
    await context.addInitScript(() => { try { localStorage.setItem('gpu-python-lab:code-runner-intro:1', '1'); } catch { /* Not a page. */ } });
    const page = await context.newPage(), box = page.locator('#app-status-dialog');
    const shot = async name => { if (shots) await page.screenshot({path: path.join(shots, `offline-${name}.png`)}); };
    const says = (words, ms = 60_000) => page.waitForFunction(words => document.getElementById('app-status-dialog').innerText.includes(words), words, {timeout: ms});
    const fits = async () => assert.ok(await box.evaluate(node => node.scrollHeight <= node.clientHeight && node.scrollWidth <= node.clientWidth), 'Settings fits on one screen');
    const settled = () => page.waitForFunction(() => !document.querySelector('[data-run]').disabled, null, {timeout: 90_000});

    // Nothing of the runtime is read until the learner asks.
    const asked = [];
    context.on('request', request => { if (request.url().includes('/runtime-gpu/')) asked.push(request.url()); });
    await page.goto(course);
    await page.waitForFunction(() => window.courseCopyReady);
    await page.click('#app-status-open');
    await says('You can save this course on this device, to use every lesson without a connection.');
    assert.deepEqual(asked, []);
    assert.equal(await page.isVisible('#runtime-name'), false);
    await fits(); await shot('settings');
    await page.click('#runtime-look');
    await says('This course is not saved on this device.');
    await page.locator('#runtime-save:enabled').waitFor();
    assert.match(await page.textContent('#runtime-size'), /^About \d+\.\d MB\.$/);
    await shot('before');
    await page.click('#runtime-save');
    await says('Every lesson is saved on this device, with the files that run your programs. Every file was checked.');
    await shot('saved');
    assert.doesNotMatch((await box.innerText()).replace(/Source of.*/g, ''), /Linux|undefined/);

    // The server is gone. Every page of the list opens, each as a new load.
    const pages = await page.evaluate(async () => (await (await fetch('course-files.json')).json()).files.map(({path}) => path).filter(name => name.endsWith('index.html')));
    if (server) {
      server.removeAllListeners('exit');
      await new Promise(done => { server.once('exit', done); server.kill(); });
    } else await context.setOffline(true);
    // Nothing comes from the network now, also not through the course's worker.
    assert.equal(await page.evaluate(() => fetch(`deploy.py?${Math.random()}`).then(reply => reply.status, () => 'no connection')), 'no connection');
    assert.ok(pages.length >= 8, String(pages.length));
    for (const name of pages) {
      const answer = await page.goto(course + name.replace(/index\.html$/, ''));
      assert.equal(answer.status(), 200, name);
      await page.locator('main h1').waitFor({state: 'attached'});
    }
    // The course's own program runs, and then a kernel that nobody compiled before, which needs the compiler.
    const {COURSE} = await import('../content/course.mjs'), {solved} = await import('../src/answer.mjs');
    const task = COURSE.chapters[0].units.find(unit => unit.isTask);
    await page.goto(`${course}${task.key}/`);
    await page.waitForSelector('html[data-ready]');
    await page.fill('[data-code]', solved(task.fix) + '\n# mine\n');
    await page.click('[data-run]'); await settled();
    assert.match(await page.textContent('[data-status]'), /^The program ran to its end/);
    assert.match(await page.textContent('[data-fix-feedback]'), /^Yes/);
    await page.fill('[data-code]', solved(task.fix).replace('min(4 * a[i], 255)', 'max(min(4 * a[i], 255), 0)') + '\n# mine\n');
    await page.click('[data-run]'); await settled();
    assert.match(await page.textContent('[data-status]'), /^The program ran to its end/);
    assert.match(await page.textContent('[data-fix-feedback]'), /^Yes/);
    await shot('run');
    // A link to another page stays in this window, so the simulated GPU stays too.
    await page.evaluate(() => { window.same = true; });
    await page.click('.place a');
    await page.waitForFunction(() => document.querySelector('ol.lessons'));
    assert.equal(await page.evaluate(() => window.same), true);
    await page.goBack();
    await page.waitForFunction(() => document.querySelector('[data-code]')?.value.includes('# mine'));

    // Work goes to a file, and comes back after the browser forgot it.
    await page.click('#app-status-open');
    await says('This course is saved on this device.');
    if (ENGINE !== 'webkit') {
      const key = `gpu-python:lesson:${task.key}`, [download] = await Promise.all([page.waitForEvent('download'), page.click('#work-file-export')]);
      const file = await download.path();
      assert.ok(key in JSON.parse(fs.readFileSync(file)).work);
      await page.evaluate(() => { for (const key of Object.keys(localStorage)) if (key.startsWith('gpu-python:lesson:')) localStorage.removeItem(key); });
      await page.reload();
      await page.waitForSelector('html[data-ready]');
      assert.doesNotMatch(await page.inputValue('[data-code]'), /# mine/);
      await page.setInputFiles('#work-file-input', {name: 'work.json', mimeType: 'application/json', buffer: fs.readFileSync(file)});
      await page.waitForSelector('.work-file-notice');
      assert.match(await page.inputValue('[data-code]'), /# mine/);
      await shot('import');
    }
    assert.deepEqual(errors, []);
    console.log(`PASS the course without a connection, ${pages.length} pages`);
  } finally {
    await browser.close();
    server?.kill();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
