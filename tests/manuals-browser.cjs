// SPDX-License-Identifier: MIT
// The Numba, NumPy and Python pages that the course ships (manuals/), in the Manuals panel: an entry's
// button opens its page at its part, with the licence notice at the end, and Back goes to the list
// again. Every page and part that an entry names opens. A lesson keeps its own pages for use without
// a connection, and no other page of the set (keepAll is off). At 390 and 1280 px, light and dark, the
// panel stays in the window.
//   node tests/manuals-browser.cjs        SHOTS=DIR also saves screenshots, at twice the pixels
// Playwright is found through NODE_PATH. CHROMIUM names the browser.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {spawn} = require('node:child_process');
const {chromium} = require('playwright');

const root = path.dirname(__dirname), PORT = Number(process.env.PORT ?? 8371), SHOTS = process.env.SHOTS;
const LESSON = 'first-gpu-programs/end-of-array/';

(async () => {
  const server = spawn(process.execPath, [path.join(root, 'serve.mjs'), '--port', String(PORT)], {stdio: ['ignore', 'pipe', 'inherit']});
  await new Promise((done, fail) => { server.stdout.once('data', done); server.once('exit', code => fail(Error(`serve.mjs ended: ${code}`))); });
  const ROOT = `http://127.0.0.1:${PORT}/gpu-python-lab/`;
  const {REFERENCE} = await import('../content/manuals.mjs');
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM || undefined, args: ['--no-sandbox']});
  try {
    for (const [width, height] of [[390, 844], [1280, 800]]) for (const colorScheme of ['light', 'dark']) {
      const context = await browser.newContext({viewport: {width, height}, deviceScaleFactor: 2, colorScheme, reducedMotion: 'reduce'});
      const page = await context.newPage(), errors = [];
      page.on('pageerror', error => errors.push(String(error)));
      const panel = page.locator('#manuals-dialog');
      await page.goto(ROOT + LESSON);
      await page.waitForSelector('#manuals-open');
      await page.click('#manuals-open');
      const call = panel.locator('.manuals-call[data-call="to-device"]');
      await call.locator('summary').click();
      const read = call.locator('[data-read-page="numba-memory"]');
      await read.waitFor();
      // The button names the part it opens at. The page is here, so the entry has no link to it online.
      assert.match(await read.innerText(), /^Read Memory Management at /);
      assert.equal(await call.locator('a[href*="readthedocs"]').count(), 0, 'no link online beside a page that is here');
      await read.click();
      const article = panel.locator('[data-manual-body] article[data-page="numba-memory"]');
      await article.waitFor();
      await page.waitForFunction(() => document.activeElement?.id === 'numba.cuda.to_device');
      const notice = await article.evaluate(node => {
        const last = node.lastElementChild, box = last.getBoundingClientRect();
        return {id: last.id, height: box.height, text: last.innerText};
      });
      assert.equal(notice.id, 'licence-notice');
      assert.ok(notice.height > 20, 'the notice has a size');
      assert.match(notice.text, /BSD 2-Clause/);
      assert.match(notice.text, /Copyright \(c\) 2012, Anaconda, Inc\./);
      assert.match(notice.text, /0\.68\.1/);
      const fits = await panel.evaluate(node => {
        const box = node.getBoundingClientRect();
        const ok = box.left >= 0 && box.right <= innerWidth + 0.5 && box.top >= 0 && box.bottom <= innerHeight + 0.5 &&
          node.scrollWidth <= node.clientWidth && document.documentElement.scrollWidth <= innerWidth;
        const wide = [...node.querySelectorAll('*')].filter(el => el.getBoundingClientRect().right > node.getBoundingClientRect().right + 1).slice(0, 5).map(el => `${el.tagName}.${el.className} ${Math.round(el.getBoundingClientRect().width)}`);
        return ok || {box: [box.left, box.right, box.top, box.bottom], innerWidth, innerHeight, sw: node.scrollWidth, cw: node.clientWidth, doc: document.documentElement.scrollWidth, wide};
      });
      assert.ok(fits === true, 'the panel fits the window and does not scroll sideways: ' + JSON.stringify(fits));
      const back = panel.locator('[data-manuals-back]');
      assert.ok((await back.boundingBox()).height >= 43.5, 'Back is at least 44 px high');
      if (SHOTS) {
        fs.mkdirSync(SHOTS, {recursive: true});
        await page.screenshot({path: path.join(SHOTS, `numba-memory-${width}-${colorScheme}.png`)});
        await article.locator('#licence-notice').scrollIntoViewIfNeeded();
        await page.screenshot({path: path.join(SHOTS, `notice-${width}-${colorScheme}.png`)});
      }
      await back.click();
      assert.ok(await call.evaluate(node => !node.closest('[hidden]')), 'Back shows the list again');
      assert.equal(await page.evaluate(() => document.activeElement?.dataset.readPage), 'numba-memory', 'the focus goes back to the button');

      if (SHOTS && colorScheme === 'light') {
        await page.keyboard.press('Escape');
        await page.click('#manuals-open');
        const np = panel.locator('.manuals-call[data-call="np-zeros"]');
        await np.locator('summary').click();
        await np.locator('[data-read-page="numpy.zeros"]').click();
        await panel.locator('[data-manual-body] article[data-page="numpy.zeros"]').waitFor();
        await page.screenshot({path: path.join(SHOTS, `numpy-zeros-${width}-${colorScheme}.png`)});
      }

      if (width === 1280 && colorScheme === 'light') {
        // A lesson keeps the pages its entries name, once the page is idle, and no other page of the set.
        const own = new Set(REFERENCE.lessons[LESSON.slice(0, -1)].map(key => REFERENCE.calls.find(item => item.id === key).page).filter(Boolean));
        assert.ok(own.has('numba-memory') && own.has('numpy.zeros'));
        await page.waitForFunction(async wanted => {
          const kept = [];
          for (const name of await caches.keys()) for (const request of await (await caches.open(name)).keys()) kept.push(new URL(request.url).pathname);
          return wanted.every(id => kept.some(file => file.endsWith(`/manuals/pages/${id}.html`)));
        }, [...own], {timeout: 30000, polling: 500});
        const kept = await page.evaluate(async () => {
          const found = [];
          for (const name of await caches.keys()) for (const request of await (await caches.open(name)).keys()) found.push(new URL(request.url).pathname);
          return found.filter(file => /\/manuals\/pages\//.test(file)).map(file => file.split('/').pop().replace(/\.html$/, ''));
        });
        // The worker may move its copies between caches meanwhile, so this checks only that nothing else is kept.
        assert.deepEqual(kept.filter(id => !own.has(id)), [], 'only the lesson\'s own pages are kept');
        // Every page and part that an entry names opens there.
        const pairs = [...new Set(REFERENCE.calls.filter(item => item.page).map(item => `${item.page}#${item.anchor ?? ''}`))];
        assert.ok(pairs.length >= 15, `${pairs.length} pages and parts`);
        for (const pair of pairs) {
          const [id, anchor] = pair.split('#');
          await page.evaluate(([id, anchor]) => {
            const link = document.createElement('a');
            link.href = `?manual=${id}` + (anchor ? `&manual-at=${anchor}` : '');
            link.dataset.manualPage = id; if (anchor) link.dataset.manualAnchor = anchor; link.textContent = id;
            document.querySelector('main').append(link);
            link.click();
            link.remove();
          }, [id, anchor]);
          await panel.locator(`[data-manual-body] article[data-page="${id}"]`).waitFor();
          if (anchor) await page.waitForFunction(([id, anchor]) => {
            const target = document.querySelector(`#manuals-dialog article[data-page="${id}"] [id="${CSS.escape(anchor)}"]`);
            return target?.classList.contains('is-target') && document.activeElement === target;
          }, [id, anchor]);
          assert.equal(await panel.locator('[data-manual-body] #licence-notice').count(), 1, pair);
          await page.keyboard.press('Escape');
        }
      }
      assert.deepEqual(errors, []);
      await context.close();
    }
    console.log('PASS Manual set');
  } finally { await browser.close(); server.kill(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
