// SPDX-License-Identifier: MIT
// The pages in a real browser, with and without a runtime.
//   node tests/browser.cjs                      without a runtime
//   GPU_RELEASE=DIR node tests/browser.cjs      both. DIR is as in serve.mjs
//   HOSTED=ADDRESS node tests/browser.cjs       the published site
// Playwright is found through NODE_PATH. CHROMIUM names the browser. ONLY=words runs only the
// checks with these words in their name.
const assert = require('node:assert/strict');
const path = require('node:path');
const {spawn} = require('node:child_process');
const {chromium} = require('playwright');

const root = path.dirname(__dirname), release = process.env.GPU_RELEASE, hosted = process.env.HOSTED;
const PORT = Number(process.env.PORT ?? 8361), WIDTHS = [320, 390, 820, 1280];
const height = width => width < 600 ? 844 : width === 820 ? 1180 : 800;
const servers = [];
async function serve(port, args = []) {
  const child = spawn(process.execPath, [path.join(root, 'serve.mjs'), '--port', String(port), ...args], {stdio: ['ignore', 'pipe', 'inherit']});
  servers.push(child);
  await new Promise((done, fail) => { child.stdout.once('data', done); child.once('exit', code => fail(Error(`serve.mjs ended: ${code}`))); });
  return `http://127.0.0.1:${port}/gpu-python-lab/`;
}
let failed = 0;
async function check(name, task) {
  if (process.env.ONLY && !new RegExp(process.env.ONLY).test(name)) return;
  try { await task(); console.log(`ok   ${name}`); } catch (error) { failed++; console.log(`FAIL ${name}\n     ${String(error.stack ?? error).split('\n').slice(0, 16).join('\n     ')}`); }
}
// The words of a lesson's HTML, as a page shows them: the tags left out, until none is left.
const untagged = html => { let words = html, before; do { before = words; words = words.replace(/<[^<>]*>/g, ''); } while (words !== before); return words; };
const contrast = () => {
  const parse = text => (text.match(/[\d.]+/g) ?? []).map(Number), found = [];
  const light = ([r, g, b]) => [r, g, b].map(v => { v /= 255; return v <= .03928 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4; }).reduce((sum, v, i) => sum + v * [.2126, .7152, .0722][i], 0);
  for (const node of document.querySelectorAll('body *')) {
    if (!node.checkVisibility() || node.getClientRects()[0]?.width <= 1 || ![...node.childNodes].some(child => child.nodeType === 3 && child.textContent.trim())) continue;
    let under = node, back;
    for (; under; under = under.parentElement) { back = parse(getComputedStyle(under).backgroundColor); if (back[3] !== 0 && back.length) break; }
    if (!under) back = parse(getComputedStyle(document.documentElement).backgroundColor);
    const style = getComputedStyle(node), [a, b] = [light(parse(style.color)), light(back)].sort((x, y) => y - x), ratio = (a + .05) / (b + .05);
    if (ratio < 4.5) found.push(`${node.tagName}.${node.className} ${ratio.toFixed(2)} ${node.textContent.trim().slice(0, 30)}`);
  }
  return found;
};
const layout = () => {
  const wide = document.documentElement.scrollWidth - innerWidth, small = [];
  for (const node of document.querySelectorAll('button, select, a.button, .pager a, .place a, .lessons a, .home-rows a, .lesson-choice, .brand, .header-actions a, .lesson-quiet, .button, summary')) {
    if (!node.checkVisibility()) continue;
    const box = node.getBoundingClientRect();
    if (box.height < 43.5 || box.width < 43.5) small.push(`${node.textContent.trim().slice(0, 25)} ${box.width.toFixed()}x${box.height.toFixed()}`);
  }
  const header = document.querySelector('.site-header'), middles = [...header.querySelectorAll('a, button')].filter(node => node.checkVisibility()).map(node => { const box = node.getBoundingClientRect(); return (box.top + box.bottom) / 2; }), rows = Math.max(...middles) - Math.min(...middles) < 8 ? 1 : 2;
  const ids = [...document.querySelectorAll('[id]')].map(node => node.id), twice = ids.filter((id, i) => ids.indexOf(id) !== i);
  const unnamed = [...document.querySelectorAll('button, a, input, select, textarea')].filter(node => node.checkVisibility() && !(node.getAttribute('aria-label') || node.textContent.trim() || node.labels?.length)).length;
  return {wide, small, twice, unnamed, rows};
};

(async () => {
  const {COURSE, nameOf} = await import('../content/course.mjs'), {solved} = await import('../src/answer.mjs'), {WAIT, NO_RUNTIME} = await import('../src/map.mjs');
  const units = COURSE.chapters.flatMap(chapter => chapter.units), lessons = units.filter(unit => !unit.isTask), [first, second] = lessons, task = units.find(unit => unit.isTask);
  const pages = ['', `${COURSE.how.folder}/`, `${COURSE.topics}/`, ...COURSE.chapters.map(item => `${item.folder}/`), ...units.map(unit => `${unit.key}/`), ...COURSE.projects.map(project => `${project.key}/`)];
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM || undefined, args: ['--no-sandbox']});
  const plain = hosted ?? await serve(PORT), live = hosted ?? (release ? await serve(PORT + 1, ['--release', release]) : null);
  if (!live) console.log('skip everything that runs a program: GPU_RELEASE is not set');
  // The introduction to the code runner covers the page at the first run. Only the checks of it see it.
  const open = async (base, {intro = false, ...options} = {}) => {
    const context = await browser.newContext({viewport: {width: 390, height: 844}, reducedMotion: 'reduce', ...options});
    if (!intro) await context.addInitScript(() => { try { localStorage.setItem('gpu-python-lab:code-runner-intro:1', '1'); } catch { /* Not a page. */ } });
    const page = await context.newPage(), errors = [];
    page.on('pageerror', error => errors.push(String(error)));
    page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
    page.on('response', reply => { if (reply.status() >= 400) errors.push(`${reply.status()} ${reply.url()}`); });
    page.on('dialog', dialog => dialog.accept());
    const go = async address => {
      const reply = await page.goto(base + address);
      if (reply && reply.status() >= 400) throw new Error(`${address} answered ${reply.status()}`);
      await page.waitForSelector('html[data-ready]').catch(() => { throw new Error(`${address} did not start: ${errors.join(' | ') || 'the page has no error'}`); });
    };
    return {page, context, errors, go};
  };
  const text = (page, name) => page.locator(`[data-${name}]`).innerText();
  const settled = page => page.waitForFunction(() => !document.querySelector('[data-run]').disabled, null, {timeout: 90_000});
  const run = async page => { await page.click('[data-run]'); await settled(page); };
  const rest = page => page.waitForTimeout(450);
  const step = async (page, name) => { await page.click(`[data-next=${name}]:visible`); await rest(page); };
  // A page that the browser loads in full has the lesson's name and title before its script has drawn
  // the steps: the page is ready once the script has set data-ready on <html>.
  const arrived = (page, unit) => page.waitForFunction(([key, title]) => document.querySelector('article')?.dataset.lesson === key && document.title.startsWith(title)
    && location.pathname.endsWith(`/${key}/`) && document.documentElement.dataset.ready === '', [unit.key, nameOf(unit)]);
  // The words of every button in the main colour. There is one at a time.
  const main = page => page.evaluate(() => {
    const probe = document.body.appendChild(document.createElement('i'));
    probe.style.color = 'var(--accent)';
    const colour = getComputedStyle(probe).color;
    probe.remove();
    return [...document.querySelectorAll('.lesson-form :is(button, a)')].filter(node => node.checkVisibility() && getComputedStyle(node).backgroundColor === colour).map(node => node.textContent);
  });

  for (const [kind, base] of [['no runtime', plain], ['runtime', live]].filter(([, base]) => base)) for (const theme of ['light', 'dark']) {
    await check(`every page, ${kind}, ${theme}: fits ${WIDTHS.join(', ')} px, targets, contrast, names`, async () => {
      const {page, context, errors, go} = await open(base, {colorScheme: theme});
      for (const address of pages) {
        await go(address);
        for (const width of WIDTHS) {
          await page.setViewportSize({width, height: height(width)});
          await page.waitForFunction(() => { const form = document.querySelector('[data-current]'); return !form || form.classList.contains('is-wide') === matchMedia('(min-width: 48rem)').matches; });
          const {wide, small, twice, unnamed, rows} = await page.evaluate(layout);
          assert.ok(wide <= 0, `${address} at ${width}: ${wide} px too wide`);
          assert.deepEqual([small, twice, unnamed], [[], [], 0], `${address} at ${width}`);
          assert.equal(rows, 1, `${address} at ${width}: the header takes ${rows} rows`);
          const code = page.locator('[data-code]');
          if (await code.count()) assert.ok(await code.evaluate(node => node.scrollWidth <= node.clientWidth), `${address} at ${width}: a program line is cut`);
        }
        assert.deepEqual(await page.evaluate(contrast), [], address);
      }
      assert.deepEqual(errors, []);
      await context.close();
    });
  }
  await check('every link leads somewhere', async () => {
    const {page, context, go} = await open(plain), seen = new Set();
    for (const address of pages) {
      await go(address);
      for (const link of await page.$$eval('a[href]', nodes => nodes.map(node => node.href))) if (link.startsWith(plain)) seen.add(link);
    }
    for (const link of seen) {
      const reply = await page.request.get(link.split('#')[0]);
      assert.equal(reply.status(), 200, link);
      if (/#[\w-]+$/.test(link)) assert.ok((await reply.text()).includes(`id="${link.split('#')[1]}"`), link);
    }
    await context.close();
  });
  // The owner's rule. Step 3 stands folded here, so the check opens it, as a learner does later.
  await check('on a phone of 320 px every word in the pictures of a lesson is at least 11 px', async () => {
    const {page, context, errors, go} = await open(plain, {viewport: {width: 320, height: 700}}), small = [];
    for (const lesson of lessons) {
      await go(`${lesson.key}/`);
      const {maps, words} = await page.evaluate(() => {
        for (let node = document.querySelector('.map'); node !== document.body; node = node.parentElement) { node.hidden = false; if (getComputedStyle(node).display === 'none') node.style.display = 'block'; }
        const measure = where => [...document.querySelectorAll(`${where} svg`)].flatMap(svg => [...svg.querySelectorAll('text')].filter(node => node.textContent.trim()).map(node => [node.textContent, parseFloat(getComputedStyle(node).fontSize) * svg.getScreenCTM().a]));
        // Every place of step 3: some words stand only at a later one.
        const words = measure('.intro-picture'), count = Number(document.querySelector('.map-count').textContent.split(' ').at(-1));
        let maps = 0;
        for (let at = 1; at <= count; at++) { const now = measure('.map-picture'); maps += now.length > 0; words.push(...now); if (at < count) document.querySelector('.map-next').click(); }
        return {maps, words};
      });
      // A picture of the learner's own run is drawn only from a run.
      assert.equal(maps, lesson.map.live ? 0 : lesson.places.length, lesson.id);
      if (lesson.map.live) assert.equal(await page.locator('.map-picture .map-wait').innerText(), NO_RUNTIME, lesson.id);
      for (const [word, size] of words) if (size < 11) small.push(`${lesson.number} ${word} ${size.toFixed(1)}`);
    }
    assert.deepEqual(small, []);
    assert.deepEqual(errors, []);
    await context.close();
  });
  await check('without scripts every lesson can be read whole', async () => {
    const {page, context} = await open(plain, {javaScriptEnabled: false});
    for (const lesson of lessons) {
      await page.goto(`${plain}${lesson.key}/`);
      const seen = (await page.locator('main').innerText()).replace(/\s+/g, ' '), words = html => html.replace(/<[^>]+>/g, '').replace(/&lt;/g, '<').replace(/\s+/g, ' ');
      for (const part of ['Programs cannot run here yet', words(lesson.why['']), ...lesson.places.map(({say}) => words(say)), words(lesson.fix.goal), ...lesson.map.live ? [NO_RUNTIME] : []]) assert.ok(seen.includes(part), `${lesson.id}: ${part}`);
      assert.equal(await page.locator('[data-run]').isVisible(), false);
    }
    await context.close();
  });
  await check('without a runtime no control offers to run a program', async () => {
    if (hosted) return;
    const {page, context, go} = await open(plain);
    for (const unit of units) {
      await go(`${unit.key}/`);
      assert.doesNotMatch(await page.locator('main').innerText(), /choose Run/i, unit.id);
      for (const button of ['run', 'stop', 'reset']) assert.equal(await page.locator(`[data-${button}]:visible`).count(), 0, `${unit.id}: ${button}`);
    }
    await context.close();
  });
  // Without a runtime there are no steps to open.
  if (live) await check('the text above the steps is one closed line in the step to fix, and open in the others', async () => {
    for (const width of [390, 820]) {
      const {page, context, errors, go} = await open(live, {viewport: {width, height: 900}}), line = page.locator('.lesson-start'), words = page.locator('article .intro');
      const state = async () => [await line.isVisible(), await words.isVisible()], tap = async id => { await page.click(`[data-step=${id}] .step-title button`); await page.waitForTimeout(450); };
      await go('first-gpu-programs/first-value/');
      for (const id of ['', 'run', 'why']) { if (id) await tap(id); assert.deepEqual(await state(), [false, true], `${width} ${id}`); }
      await tap('fix');
      assert.deepEqual(await state(), [true, false], String(width));
      const title = await page.locator('[data-step=fix] .step-title').boundingBox();
      assert.ok(title.y >= 0 && title.y < 600, `the step is in view at ${title.y}`);
      await line.click();
      assert.deepEqual(await state(), [true, true]);
      await tap('read');
      assert.deepEqual(await state(), [false, true]);
      await tap('fix');
      assert.deepEqual(await state(), [true, false]);
      await page.reload(); await page.waitForSelector('article[data-ready]');
      assert.deepEqual(await state(), [true, false], 'after a reload');
      // The text above the steps closes and opens, and the steps stay where they are on the screen.
      if (width === 820) for (const id of ['fix', 'read', 'fix', 'read']) {
        await page.evaluate(() => scrollBy({top: document.querySelector('.lesson-form').getBoundingClientRect().top - 8, behavior: 'instant'}));
        await page.waitForTimeout(100);
        const [before, after] = await page.evaluate(id => { const top = () => document.querySelector('.lesson-form').getBoundingClientRect().top, was = top(); document.querySelector(`[data-step=${id}] .step-title button`).click(); return [was, top()]; }, id);
        assert.ok(Math.abs(after - before) < 2, `the steps moved from ${before} to ${after} (${id})`);
        await page.waitForTimeout(450);
      }
      assert.deepEqual(errors, []);
      await context.close();
    }
  });
  await check('text at 200% still fits, at 320, 390 and 1280 px', async () => {
    const {page, context, go} = await open(live ?? plain);
    for (const address of pages) for (const width of [320, 390, 1280]) {
      await page.setViewportSize({width, height: height(width)});
      await go(address);
      await page.evaluate(wider => {
        document.documentElement.style.fontSize = '200%';
        for (const node of document.querySelectorAll('[data-reset]')) { node.hidden = false; node.textContent = 'Reset this program'; }
        if (wider) for (const node of document.querySelectorAll('body, body *')) if (!/mono/.test(getComputedStyle(node).fontFamily)) node.style.fontFamily = 'DejaVu Sans, Verdana, sans-serif';
      }, width > 320);
      const {wide} = await page.evaluate(layout);
      assert.ok(wide <= 0, `${address} at ${width}: ${wide} px too wide`);
      // The box of the picture cuts off what is too wide, so the page itself does not get wider.
      const cut = await page.evaluate(() => {
        const box = document.querySelector('.map'); if (!box) return 0;
        const body = box.closest('.step-body'); body.hidden = false; for (const node of body.querySelectorAll('[data-explain]')) node.hidden = false;
        return box.scrollWidth - box.clientWidth;
      });
      assert.ok(cut <= 0, `${address} at ${width}: ${cut} px of the picture's box are cut off`);
    }
    await context.close();
  });
  await check('a link changes the page in the same window, Back returns to the same place, and a page that does not come loads as usual', async () => {
    const {page, context, errors, go} = await open(plain);
    await go(`${COURSE.chapters[0].folder}/`);
    await page.evaluate(() => { window.same = true; });
    await page.setViewportSize({width: 390, height: 400});
    await page.locator(`[data-lesson="${lessons[3].key}"] a`).scrollIntoViewIfNeeded();
    const down = await page.evaluate(() => scrollY);
    assert.ok(down > 0);
    await page.click(`[data-lesson="${lessons[3].key}"] a`); await arrived(page, lessons[3]);
    assert.deepEqual(await page.evaluate(() => [scrollY, document.activeElement.tagName, window.same]), [0, 'H1', true]);
    for (const link of await page.$$eval('header a, footer a', nodes => nodes.map(node => node.href))) if (link.startsWith(plain) && !link.includes('#')) assert.equal((await page.request.get(link)).status(), 200, link);
    await page.goBack(); await page.waitForFunction(() => document.querySelector('ol.lessons'));
    assert.deepEqual(await page.evaluate(() => [Math.round(scrollY), window.same]), [Math.round(down), true]);
    assert.deepEqual(errors, []);
    await page.evaluate(() => { window.fetch = () => Promise.reject(Error('No connection.')); });
    await page.click(`[data-lesson="${first.key}"] a`); await arrived(page, first);
    assert.equal(await page.evaluate(() => window.same), undefined);
    await context.close();
  });
  await check('after an update of the course, a link in an open window loads the new page in full, and Back does too', async () => {
    const {page, context, errors, go} = await open(plain, {serviceWorkers: 'block'}), same = () => page.evaluate(() => window.same);
    await go(`${COURSE.chapters[0].folder}/`);
    await page.evaluate(() => { window.same = true; });
    await page.click(`[data-lesson="${first.key}"] a`); await arrived(page, first);
    assert.equal(await same(), true);
    // The course's worker is off here, because the test changes the answers between it and the page.
    // From now on every page of the site is of another version.
    await context.route(url => url.pathname.endsWith('/'), async route => { const reply = await route.fetch(); await route.fulfill({response: reply, body: (await reply.text()).replace(/\?v=\w+"/g, '?v=0123456789ab"')}); });
    await page.goBack(); await page.waitForFunction(() => document.querySelector('ol.lessons') && !window.same && document.documentElement.dataset.ready === '');
    await page.evaluate(() => { window.same = 'new'; });
    await page.click(`[data-lesson="${second.key}"] a`); await arrived(page, second);
    assert.equal(await same(), 'new', 'one full load is enough');
    assert.deepEqual(errors, []);
    await context.close();
  });
  await check('the home page: Start, then Continue, the count of a chapter, and the end of what is there', async () => {
    const {page, context, go} = await open(plain);
    await go('');
    assert.equal(await text(page, 'next-link'), 'Start');
    const finish = keys => page.evaluate(keys => { for (const key of keys) localStorage.setItem(`gpu-python:lesson:${key}`, '{"done":true}'); }, keys);
    await finish([first.key]); await go('');
    assert.deepEqual([await text(page, 'next-link'), await text(page, 'next-title'), await page.locator('[data-chapter] [data-state]').first().innerText()], ['Continue', nameOf(second), `1 of ${COURSE.chapters[0].units.length} done`]);
    await page.click('[data-next-link]'); await arrived(page, second);
    await finish(units.map(({key}) => key)); await go('');
    // The chapters of a closed part are in the page too, so their text counts.
    assert.deepEqual(await page.locator('[data-chapter] [data-state]').allTextContents(), COURSE.chapters.map(() => 'Done'));
    await context.close();
  });
  await check('Start the course again clears the lessons, and Undo brings the work back', async () => {
    const {page, context, go} = await open(plain), key = `gpu-python:lesson:${first.key}`, stored = () => page.evaluate(name => localStorage.getItem(name), key);
    await go(''); await page.evaluate(name => localStorage.setItem(name, '{"done":true}'), key);
    await page.click('#app-status-open'); await page.click('#course-reset-start');
    assert.match(await page.textContent('#course-reset-question'), /^Start GPU Programming in Python again\? This clears your programs, your answers and the done marks in 1 lesson or task\./);
    await page.click('#course-reset-confirm'); await page.waitForSelector('.course-reset-notice');
    assert.equal(await stored(), null);
    await go(''); await page.click('#app-status-open'); await page.click('#course-reset-start');
    await page.waitForFunction(name => localStorage.getItem(name), key);
    await context.close();
  });
  await check('Settings keeps a theme, and offers to save the course', async () => {
    const {page, context, go} = await open(plain, {colorScheme: 'light'});
    await go(''); await page.click('#app-status-open'); await page.getByLabel('Dark').check();
    assert.match(await page.locator('#app-status-dialog').innerText(), /You can save this course on this device|This course cannot be saved now/);
    assert.deepEqual(await page.evaluate(contrast), []);
    await go(`${first.key}/`);
    assert.equal(await page.evaluate(() => document.documentElement.dataset.theme), 'dark');
    await context.close();
  });
  await check('Source and licences is one closed line, and no link to it is in the header', async () => {
    const {page, context, go} = await open(live ?? plain);
    for (const address of ['', `${first.key}/`]) {
      await go(address);
      assert.equal(await page.locator('#source-and-licences').isVisible(), false);
      assert.equal(await page.locator('header').getByText('Source and licences').count(), 0);
      await page.click('.source-details>summary'); await rest(page);
      assert.ok(await page.locator('#source-and-licences').isVisible());
      assert.deepEqual(await page.evaluate(contrast), []);
      assert.ok((await page.evaluate(layout)).wide <= 0);
    }
    await context.close();
  });

  if (live) {
    for (const width of [320, 390, 820, 1280]) await check(`at ${width} px the link to Source and licences stands beside Run and leaves the lesson as it is`, async () => {
      const {page, context, go} = await open(live, {viewport: {width, height: height(width)}}), link = page.getByRole('link', {name: 'Source and licences', exact: true}).locator('visible=true');
      const beside = async () => {
        assert.equal(await link.count(), 1);
        const place = await link.evaluate(node => { const row = node.closest('.controls'), run = [...row.querySelectorAll('button')].find(button => button.checkVisibility()).getBoundingClientRect(), box = node.getBoundingClientRect(); return {gap: box.left >= run.right + 6 || box.top >= run.bottom, high: box.height, edge: innerWidth - box.right}; });
        assert.ok(place.gap && place.high >= 43.5 && place.edge >= 0, JSON.stringify(place));
      };
      await go(`${task.key}/`); await beside();
      await go(`${first.key}/`); assert.equal(await link.count(), 1, 'in step 1');
      await step(page, 'run'); await beside();
      await link.click(); await rest(page);
      assert.ok(await page.locator('#source-and-licences').isVisible());
      assert.equal(await page.locator('.lesson-form').getAttribute('data-current'), 'run');
      await context.close();
    });
    await check('the marks stand behind their lines and no line is cut, also with larger text', async () => {
      const {page, context, go} = await open(live, {viewport: {width: 820, height: 1180}});
      for (const unit of lessons) {
        await go(`${unit.key}/`);
        for (const high of ['24px', '27.5px', '40px']) assert.deepEqual(await page.evaluate(high => {
          const editor = document.querySelector('.editor'), code = editor.querySelector('textarea'), each = parseFloat(high);
          editor.style.lineHeight = high;
          const {top} = editor.querySelector('.numbers').getBoundingClientRect();
          return {cut: Math.max(0, code.scrollHeight - code.clientHeight), marks: [...editor.querySelectorAll('.marker')].map(mark => { const box = mark.getBoundingClientRect(); return [Math.round(((box.top - top) / each + 1) * 100) / 100, Math.round(((box.bottom - top) / each) * 100) / 100]; })};
        }, high), {cut: 0, marks: unit.look.map(lines => [...lines])}, `${unit.id} with lines of ${high}`);
      }
      await context.close();
    });
    for (const width of [390, 820]) await check(`at ${width} px: guess, run, read and fix every lesson and the task, in one window`, async () => {
      const {page, context, errors, go} = await open(live, {viewport: {width, height: height(width)}});
      await go(`${first.key}/`);
      for (const [i, unit] of units.entries()) {
        await arrived(page, unit);
        const {fix, isTask} = unit, wanted = isTask ? null : fix.wanted;
        if (!isTask) {
          assert.deepEqual(await main(page), ['Skip the guess'], unit.id);
          await page.check(`input[value=${unit.right}]`); await step(page, 'run');
          assert.deepEqual(await main(page), ['Run'], unit.id);
          await run(page);
          // A guess about counts is answered below Output, in the pictures of what the simulated GPU counted.
          if (unit.counts) assert.deepEqual(await page.locator('[data-counts] .counts-big').allTextContents(), unit.counts.shows, unit.id);
          // A guess about cycles too. The model GPU can take a few cycles more or fewer from run to run.
          else if (unit.cycles) {
            const totals = await page.locator('[data-counts] .cycles-total').allTextContents();
            assert.equal(totals.length, unit.cycles.shows.length, unit.id);
            assert.equal(await page.locator('[data-counts] .cycles-map').count(), unit.cycles.cards.length, unit.id);
            totals.forEach((total, n) => assert.match(total, unit.cycles.shows[n], unit.id));
            assert.equal(await page.locator('[data-counts] .counts-say').count(), unit.cycles.cards.filter(({say}) => say).length, unit.id);
          // A guess about time is answered by the modelled timeline, whose numbers are the same on every run.
          } else if (unit.timeline) {
            assert.deepEqual(await page.locator('[data-counts] .timeline-total').allTextContents(), unit.timeline.shows, unit.id);
            assert.equal(await page.locator('[data-counts] .counts-say').count(), unit.timeline.cards.filter(({say}) => say).length, unit.id);
          // A guess about Output has it as its answer. "The last batch is short" asks where a wrong Output comes from.
          } else assert.equal((await text(page, 'output')).trim(), {'last-batch': '[70.]'}[unit.id] ?? unit.choices[unit.right], unit.id);
          assert.deepEqual(await main(page), ['Next: what happened'], unit.id);
          assert.match(await text(page, 'guess-feedback'), new RegExp(`^Yes, ${unit.right}\\.`));
          assert.equal(await page.locator('[data-guess-feedback]').isVisible(), true, 'the result stands below Output');
          await step(page, 'why');
          assert.equal(await page.locator('[data-guess-feedback]').isVisible(), false);
          // What stands below the picture waits for the last line, and stays when the learner starts over.
          const later = page.locator('[data-after], .lesson-try, [data-next=fix]'), shown = () => later.evaluateAll(nodes => nodes.map(node => node.checkVisibility()));
          assert.deepEqual([await shown(), await main(page)], [[false, false, false], [unit.places[0].more ? 'Next' : 'Next line']], unit.id);
          // One box holds the picture, its buttons and the text of the line. What sums up the program has a box of its own.
          assert.deepEqual([await page.locator('.map .map-say').count(), await page.locator('.map .map-steps').count(), await page.locator('.map .whole-program').count(), await page.locator('.whole-program .whole-label').count()], [1, 1, 0, 1], unit.id);
          assert.deepEqual(await page.evaluate(() => [...document.querySelectorAll('.map>:not([hidden])')].filter(node => node.checkVisibility() && node.getBoundingClientRect().right > node.parentNode.getBoundingClientRect().right).map(node => node.className)), [], `${unit.id}: nothing is cut off`);
          // Through the picture, to its end and round to the start.
          const drawn = unit.map.live ? await page.locator('.map').evaluate(node => node.run) : null;
          for (const place of [...unit.places.slice(1), unit.places[0]]) {
            await page.click('.map-steps button:last-of-type');
            assert.equal((await page.locator('.map-say').innerText()).replace(/\s+/g, ' ').replace(/^Lines? [\d to]+: /, ''), untagged(place.say + (drawn && place.ran ? ` ${place.ran(drawn)}` : '')).replace(/&lt;/g, '<'), unit.id);
            assert.equal(await page.locator(width < 768 || unit.map.lanes ? '.map-code .is-here' : '.marker.is-next').count() > 0, true, `${unit.id}: the line is marked`);
            // In a lesson with lanes, each thread's dot stands at its line, dashed where it waits.
            if (unit.map.lanes) assert.deepEqual(await page.evaluate(() => [...document.querySelectorAll('.map-code .lane-dot')].map(dot => [Number(dot.dataset.t), [...dot.closest('.map-code').children].indexOf(dot.closest('.map-code > div')) + 1, dot.classList.contains('is-waiting')])),
              place.hold || place.at ? [...place.hold ?? place.at].map((_, t) => [t, place.at?.[t] ?? place.from, Boolean(place.waits?.includes(t))]).sort((x, y) => x[1] - y[1] || x[0] - y[0]) : [], `${unit.id}: the dots`);
            assert.deepEqual(await shown(), Array(3).fill(place === unit.places.at(-1) || place === unit.places[0]), unit.id);
          }
          assert.deepEqual(await main(page), ['Next: fix a program'], unit.id);
          assert.deepEqual(await page.evaluate(contrast), [], unit.id);
          assert.ok((await page.evaluate(layout)).wide <= 0, unit.id);
          await step(page, 'fix');
          // The counts of the example do not stand under the program to mend.
          if (unit.counts || unit.cycles) assert.equal(await page.locator('[data-counts]').isVisible(), false, unit.id);
        }
        assert.deepEqual(await main(page), ['Run and check'], unit.id);
        await run(page);
        assert.match(await text(page, 'fix-feedback'), /^Not yet\./, unit.id);
        // The program to mend of "A missing wait" runs to its end, the runtime finds a missing wait, and the hint says so with the two lines.
        if (unit.id === 'missing-wait') assert.match(await text(page, 'fix-feedback'), /^Not yet\.\s+The program ran to its end, but the runtime found a missing wait, not an error in Python\. Lines 17 and 20 use the same array, and nothing makes line 20 wait for line 17\./, unit.id);
        // A program with a goal in cycles has the right output from the start, and shows its own cycles.
        if (fix.cycles) {
          // A comparison says why it is not fair instead.
          if (fix.cycles.most) assert.match(await text(page, 'fix-feedback'), /^Not yet\.\s+Output is right, but the program takes [\d,]+ cycles in this model GPU\./, unit.id);
          assert.equal(await page.locator('[data-counts] .cycles-map').count(), fix.cycles.cards.length, unit.id);
        }
        // A program with a goal in time has the right output from the start, and shows its timeline.
        if (fix.timeline?.most) {
          assert.match(await text(page, 'fix-feedback'), /^Not yet\.\s+Output is right, but the program takes [\d.,]+ (µs|ms) in the model\./, unit.id);
          assert.equal(await page.locator('[data-counts] .timeline-total').count(), fix.timeline.cards.length, unit.id);
        }
        // Printing the answer is not enough.
        if (!isTask) { await page.fill('[data-code]', `${fix.program}\nprint('${wanted}')\n`.replace(/^print\((?!').*\n/mg, '')); await run(page); assert.match(await text(page, 'fix-feedback'), /^Not yet\./, `${unit.id}: only printed`); }
        // One thread in each block hides a race on the simulated GPU, and the check still finds it.
        if (fix.race) {
          const racy = (isTask ? solved(fix).replace('cuda.atomic.add(out, k, 1)', 'out[k] += 1') : fix.program).replace(/^(\w+)\[(\d+), (\d+)\]/m, (_, name, blocks, threads) => `${name}[${blocks * threads}, 1]`);
          // Also when the launch has a sum or a call in place of a plain number.
          for (const source of [racy, racy.replace(/^(\w+)\[(\d+), 1\]/m, '$1[len([0] * $2), 2 - 1]')]) {
            await page.fill('[data-code]', source); await run(page);
            assert.match(await text(page, 'fix-feedback'), /^Not yet\.\s+On a real GPU this program could lose/, `${unit.id}: a race that does not show`);
          }
        }
        await page.fill('[data-code]', solved(fix)); await run(page);
        assert.match(await text(page, 'fix-feedback'), /^Yes, that is it\./, unit.id);
        assert.equal(await page.locator('[data-done]').isVisible(), true);
        assert.ok((await page.evaluate(layout)).wide <= 0, unit.id);
        if (i === 0) await page.evaluate(() => { window.same = true; });
        else assert.equal(await page.evaluate(() => window.same), true, 'the window stays, and the simulated GPU with it');
        await page.click('[data-done] a');
        if (!isTask) continue;
        // A task leads to the page of the next chapter, or back to its own.
        await page.waitForSelector('ol.lessons');
        if (units[i + 1]) await page.click(`[data-lesson="${units[i + 1].key}"] a`);
        else assert.equal(await page.locator('.lessons .is-done').count(), COURSE.chapters.at(-1).units.length);
      }
      assert.deepEqual(errors, []);
      await context.close();
    });
    for (const width of [390, 820]) await check(`at ${width} px: right after the run, the question says whether the guess was right`, async () => {
      const {page, context, errors, go} = await open(live, {viewport: {width, height: height(width)}}), lesson = lessons[3];
      const wrong = Object.keys(lesson.choices).find(value => value !== lesson.right);
      const seen = () => page.evaluate(() => ({ticks: [...document.querySelectorAll('.step')].map(item => item.classList.contains('is-done')), missed: document.querySelectorAll('.step.is-missed').length,
        marks: Object.fromEntries([...document.querySelectorAll('.lesson-choice')].filter(label => label.querySelector('.lesson-verdict')).map(label => [label.querySelector('input').value, label.querySelector('.lesson-verdict').textContent])),
        locked: [...document.querySelectorAll('.lesson-choice input')].every(input => input.disabled)}));
      const back = async () => { await page.locator('.step-title button').first().click(); await rest(page); };
      for (const [guess, tick, marks] of [[wrong, false, {[wrong]: 'Your guess', [lesson.right]: 'The answer'}], [lesson.right, true, {[lesson.right]: 'Your guess was right'}], ['', false, {[lesson.right]: 'The answer'}]]) {
        await go(`${lesson.key}/`);
        if (await page.locator('[data-ask] button').first().isVisible()) { await page.locator('[data-ask] button').first().click(); await rest(page); }
        if (guess) await page.check(`input[value=${guess}]`);
        assert.deepEqual(await seen(), {ticks: [false, false, false, false], missed: 0, marks: {}, locked: false}, `guess "${guess}", before the run`);
        await step(page, 'run'); await run(page); await back();
        assert.deepEqual(await seen(), {ticks: [tick, true, false, false], missed: Number(guess === wrong), marks, locked: true}, `guess "${guess}", right after the run`);
        assert.deepEqual(await main(page), ['Next: see the result']);
        await step(page, 'run'); await step(page, 'why'); await back();
        for (const from of ['at once', 'after a reload']) {
          assert.deepEqual(await seen(), {ticks: [tick, true, true, false], missed: Number(guess === wrong), marks, locked: true}, `guess "${guess}", ${from}`);
          assert.deepEqual(await page.evaluate(contrast), []);
          assert.ok((await page.evaluate(layout)).wide <= 0);
          await go(`${lesson.key}/`);
        }
      }
      assert.deepEqual(errors, []);
      await context.close();
    });
    await check('the example of every lesson can be changed as "Try a change" says', async () => {
      const {page, context, go} = await open(live), tries = {'first-value': ['out[0] = 42', 'out[3] = 42', '[ 0  0  0 42]'], 'own-place': ['10 * i', 'i * i', '[0 1 4 9]'], 'end-of-array': ['i < out.size', 'i < 6', /Line \d+: .*(place|index|bounds|size)/i], 'share-work': ['[2, 3]', '[3, 2]', '[ 0 10 20 30 40 50]'], 'read-and-write': ['2 * a[i]', 'a[i] * a[i]', '[25 36 49 64]\n[5 6 7 8]'],
        'cut-into-warps': ['[1, 40]', '[2, 20]', '[ 8  9 10 11 12 13 14 15 16 17 18 19]'], 'lost-counts': ['[1, 4]', '[4, 4]', '[4]'], 'count-starts': ['for n in range(4):', 'for n in range(3):', '9'], 'join-kernels': ['x = cuda.to_device(t)\nboth', '# x = cuda.to_device(t)\nboth', '[6. 2. 0.]\n[4. 2. 0.]'], 'experts': ['[1, 0, 1, 2, 0, 1]', '[0, 0, 0, 0, 0, 0]', '[6 0 0] [0 6 6]'], 'same-keys': ['print(made.copy_to_host())', 'print(made.copy_to_host())\nprint(k.copy_to_host())', '[15]\n[ 6.  2.  8.  2. 10.]'], 'prompt-first': ['keep[1, 4](x, k, 0)', 'keep[1, 3](x, k, 0)', '[6. 2. 8. 0. 0. 0. 0.]\n[ 6.  2.  8.  0. 10. 18.  4.]'], 'eight-bits': ['s = 0.3', 's = 0.01', '[ 0.5 -0.7  0.9 -0.3]'], 'cache-size': [/2, 3, 2\)|keep\[2/g, part => part.replace(/2/, '3'), '[24]\n[48]\n[72]'], 'probabilities': ['[2, 1, 0, 1]', '[12, 11, 10, 11]', '[0.53 0.2  0.07 0.2 ]'], 'no-overflow': ['s = np.array(scores, np.float32)\nd = cuda.to_device(s)\none = np.zeros(1, np.float32)', 's = np.array(scores, np.float64)\nd = cuda.to_device(s)\none = np.zeros(1, np.float64)', '[0.41 0.15 0.41 0.02]'], 'look-at-others': ['query = [1, 2]', 'query = [0, 0]', '[25.]'], 'count-by-kind': ['cuda.atomic.add(counts, k, 1)', 'counts[k] += 1', '[1 1 1]'], 'move-together': ['    a[i] = 10 * (i + 1)\n    out[i] = a[i + 1]', '    out[i] = a[i + 1]\n    a[i] = 10 * (i + 1)', '[0 0 0 0]'], 'wait-at-an-if': ['i < 2', 'i < 4', '[4 4 4 4]'], 'longest-loop': ['[1, 5, 2, 0]', '[2, 2, 2, 2]', '[4 4 0 0 0]'],
        'neighbours': ['x = m[i, 0]', 'x = m[0, i]', '32.0'], 'wider-numbers': ['np.float64', 'np.int8', '32'], 'along-the-row': ['out[x, y] = v', 'out[y, x] = v', '1024.0'],
        'turn-in-shared': ['out[y, x] = t[x, y]', 'out[x, y] = t[y, x]', '1.0 1.0'], 'read-once': ['a[i-1] + ', '', '62.0'], 'block-size': ['double[5, 8](a, out)', 'double[2, 20](a, out)', '80.0'],
        'what-a-warp-waits-for': ['a[i] * 2', 'i * 2', '992.0'], 'warps-take-turns': ['(32, 256)', '(32, 1024)', '265.32953\n265.32953'], 'room-for-a-block': ['double[8, 1024]', 'double[5, 1024]', '13312.0'],
        'numbers-kept-near': ['double[1, 32](a, out)\nprint', 'double[1, 32](a, out)\ndouble[1, 32](a, out)\nprint', '64.0'],
        'what-holds-it-back': ['(1, 100)', '(1, 30)', '101.0\n134.78485'], 'the-size-of-the-job': ['(32, 1024)', '(32, 256)', '256\n2048'],
        'the-same-start': ['once[1, 256](m, year, out)\nmonthly[1, 256](m, month, out)', 'monthly[1, 256](m, month, out)\nonce[1, 256](m, year, out)', '112.682495'],
        'warps-talk': ['v = a[t]\n    step = 16', 'v = a[t]\n    step = 8', '[16.]'],
        'another-result': ['total\n    if', 'total\n    cuda.syncthreads()\n    if', '[64]'], 'block-memory': ['1 - t', 't', '[10 20 30 40]'], 'block-total': ['s[0] = 0', 's[0] = 100', '[103 107]'], 'skipped-barrier': ['        cuda.syncthreads()', '    cuda.syncthreads()', '[12]'],
        'missing-values': ['np.full(6, -1)', 'np.zeros(6, np.int64)', '[ 6  0 10  4  0  0]'], 'outside-store': ['out[i + 1]', 'out[i]', '[-1  6  2 10  4 -1]'], 'rounding': ['got == want', 'np.isclose(got, want)', '[ True  True  True  True]'], 'small-numbers': ['[100000000, 2, 2, 2, 2]', '[2, 2, 2, 2, 100000000]', '100000008'],
        'pick-values': ['[3, 0, 0, 2]', '[2, 2, 2, 2]', '[5 5 5 5]'], 'own-memory': ['double[1, 4](b)', 'double[1, 4](a)', /Line \d+: .*selected device/i], 'split-work': ['np.arange(1, 9)', 'np.arange(11, 19)', '[121 144 169 196 225 256 289 324]'], 'gpu-to-gpu': ['g1.enable_peer_access', '# g1.enable_peer_access', /Line \d+: .*peer access/i], 'edge-values': ['np.ones(8, np.int64)', 'np.arange(1, 9)', '[ 3  6  9  7 11 18 21 15]'], 'trade-edges': ['np.arange(1, 9)', 'np.arange(11, 19)', '[11 12 13 14 15]\n[14 15 16 17 18]'], 'one-total': ['np.array([26])', 'np.array([5])', '[15]\n[15]'], 'running-totals': ['[3, 1, 4, 2]', '[1, 2, 3, 4]', '[ 1  3  6 10]'], 'keep-in-order': [/>= 50/g, '< 50', '[35 18 -1 -1 -1]'], 'multiply-matrices': ['[[2, 0], [1, 3]]', '[[1, 0], [0, 1]]', '[[1 2]\n [3 1]]'],
        // Part 3. An edit in two places is a pattern and a function. The times are the model's, the same on every run.
        'many-copies': ['np.ones(1024, np.float32)', 'np.ones(65536, np.float32)', '100 copies: 3143 µs\none copy: 2153 µs'], 'how-small': ['np.ones(1024, np.float32)', 'np.ones(16384, np.float32)', '100 copies: 536 µs\none copy: 536 µs'],
        'copy-once': [/1 << 15|step\[128/g, part => part === '1 << 15' ? '1 << 17' : 'step[512', '[8. 8. 8.]'], 'pinned': ['import numpy as np\n', 'import numpy as np\nfrom course import model\nmodel.pageable_gbps = 60\n', 'pageable: 213 µs\npinned: 143 µs'],
        'two-streams': ['import numpy as np\n', 'import numpy as np\nfrom course import model\nmodel.kernel_us = 60\n', '393216.0'], 'missing-wait': ['work[128, 256, t](d)', 'work[128, 256, s](d)', /^\[3\. 3\.\]\nMissingWait: program\.py, lines 16 and 18: /],
        'through-the-cpu': [/1 << 15|scale\[128/g, part => part === '1 << 15' ? '1 << 18' : 'scale[1024', '[2. 2. 2.]'], 'direct-path': [/model\.vary\('disk_gbps', 1, 15,\n.*\n/, "model.vary('disk_latency_us', 0, 140,\n           steps=8)\n", '[2. 2. 2.]'],
        'read-the-file-once': ['    cuda.synchronize()\n', '', /^\[5\. 5\. 5\.\]\nMissingWait: program\.py, lines 23 and 21: /],
        // Part 6. The Output of a change to the profile or to model.vary is the same: the browser checks that the program still runs.
        'busiest-part': ['    model.prepare(h)\n', '', '[1.9960938 1.9960938]'], 'time-one-part': ['h = np.ones(n, np.float32)', 'h = cuda.pinned_array(\n    n, np.float32)\nh[:] = 1', '[200, 113, 160, 113]'],
        'the-part-that-decides': ["model.vary('kernel_us', 0, 40,\n           steps=5)", "model.vary('cpu_us_per_mb', 0,\n           400, steps=5)", '[1.9960938 1.9960938]'],
        // Part 6, "Batches". The times are the model's, the same on every run.
        'batch-size': ['from course import model\n', 'from course import model\nmodel.kernel_us = 2\n', '1024 777 µs\n4096 233 µs\n16384 113 µs\n65536 83 µs'], 'last-batch': ['B = 4\n', 'B = 5\n', '[55.]'],
        'collate-a-batch': ['from course import model\n', 'from course import model\nmodel.copy_cost_us = 2\n', '16 copies: 37 µs\none copy: 17 µs'],
        // Managed memory. The pages that move change the time, not Output.
        'one-array': [/1 << 16|work\[256/g, part => part === '1 << 16' ? '1 << 17' : 'work[512', '[3. 3. 3.]'], 'pages-that-move': [/1 << 16|work\[256/g, part => part === '1 << 16' ? '1 << 14' : 'work[64', '[2. 2. 2.]'],
        'wait-once': ['range(3)', 'range(6)', '[127. 127. 127.]']};
      for (const lesson of lessons) {
        await go(`${lesson.key}/`); await step(page, 'run'); await run(page); await step(page, 'why'); await page.click('.map-skip button');
        const trial = page.locator('.lesson-try');
        if (!await trial.evaluate(node => node.open)) { await trial.locator('summary').click(); await rest(page); }
        await page.fill('[data-code]', lesson.program.replace(...tries[lesson.id])); await run(page);
        const got = (await text(page, 'output')).trim(), [, , want] = tries[lesson.id];
        if (want instanceof RegExp) { console.log(`     ${got}`); assert.match(got, want); } else assert.equal(got, want, lesson.id);
        // The notes under the pictures are about the example: after a change they are left out.
        if (lesson.counts || lesson.cycles) assert.deepEqual([await page.locator('[data-counts] .counts-say').count(), await page.locator('[data-counts]').isVisible()], [0, true], lesson.id);
      }
      await context.close();
    });
    await check('a block with more threads than its shared array has places is explained, and nothing runs', async () => {
      const {page, context, errors, go} = await open(live), unit = units.find(({id}) => id === 'turn-each-row');
      await go(`${unit.key}/`);
      await page.fill('[data-code]', solved(unit.fix).replace('turn[16, 32]', 'turn[1, 512]')); await run(page);
      assert.match(await text(page, 'fix-feedback'), /^Not yet\.\s+A block has 512 threads, and s has 32 places\./);
      assert.deepEqual([await text(page, 'status'), await text(page, 'output'), await page.locator('[data-counts]').isVisible()], ['The program was not run.', '', false]);
      // The same mistake in an example, which has no hints: the words stand beside Run, and it is no answer to the guess.
      const lesson = units.find(({id}) => id === 'block-memory'), wide = lesson.program.replace(/^(\w+)\[(\d+), (\d+)\]/m, '$1[1, 512]');
      assert.notEqual(wide, lesson.program);
      await go(`${lesson.key}/`); await step(page, 'run'); await page.fill('[data-code]', wide); await run(page);
      assert.match(await text(page, 'status'), /^The program was not run\. A block has 512 threads, and \w+ has \d+ places\./);
      assert.equal(await page.locator('[data-guess-feedback]').isVisible(), false);
      const note = page.locator('#main').getByText('The question is about the program as given.');
      assert.match((await note.allInnerTexts()).join(' '), /Your changed program was not run\./);
      assert.doesNotMatch(await page.locator('#main').innerText(), /The last run was of your changed program/);
      // Back to the program as given: no step says that a run did not finish.
      await page.locator('[data-reset]').click(); await page.click('[data-step=why] .step-title button');
      const told = await page.locator('#main').innerText();
      assert.match(told, /Run the program first\. Then the explanation is here\./);
      assert.doesNotMatch(told, /did not finish/i);
      // A task with a picture says it too, shows no picture, and Run stays ready.
      await go(`${task.key}/`); await page.fill('[data-code]', wide); await run(page);
      assert.match(await text(page, 'fix-feedback'), /^Not yet\.\s+A block has 512 threads/);
      assert.deepEqual([await page.locator('[data-compare]').isVisible(), await page.locator('[data-run]').isEnabled()], [false, true]);
      // A project says it in a hint, and its step is not done.
      const [project] = COURSE.projects;
      await go(`${project.key}/`);
      await page.fill('[data-code]', wide); await run(page);
      assert.match(await text(page, 'fix-feedback'), /^Not right yet\.\s+A block has 512 threads, and \w+ has \d+ places\./);
      assert.deepEqual([await text(page, 'status'), await text(page, 'output'), await page.locator('[data-next-step]').isVisible()], ['The program was not run.', '', false]);
      // The refused program is kept. A new page does not make it ready for a run, and the simulated GPU works at once.
      await page.reload(); await page.waitForSelector('html[data-ready]');
      assert.equal(await page.inputValue('[data-code]'), wide);
      await page.fill('[data-code]', project.steps[0].answer); await run(page);
      assert.match(await text(page, 'fix-feedback'), /^Step 1 done\./);
      await go(`${unit.key}/`);
      // The simulated GPU still works, and the right answer passes.
      await page.fill('[data-code]', solved(unit.fix)); await run(page);
      assert.match(await text(page, 'fix-feedback'), /^Yes, that is it\./);
      assert.deepEqual(errors, []);
      await context.close();
    });
    await check('three wrong tries offer the answer, it changes no program, and Start again clears the lesson', async () => {
      const {page, context, go} = await open(live);
      await go(`${task.key}/`);
      const ask = page.getByRole('button', {name: 'Show the answer'});
      await run(page); await run(page);
      for (const n of [1, 2]) { assert.equal(await ask.isVisible(), false); await page.fill('[data-code]', `${task.program}# ${n}\n`); await run(page); }
      assert.equal(await ask.isVisible(), false, 'the program as it was given is no try');
      await page.fill('[data-code]', `${task.program}# 3\n`); await run(page); await ask.click();
      assert.match(await page.locator('.answer').innerText(), /Line 8 of the program you were given should be:\s+out\[i\] = min\(4 \* a\[i\], 255\)[^]*Line 23/);
      assert.equal(await page.inputValue('[data-code]'), `${task.program}# 3\n`);
      await page.reload(); await page.waitForSelector('html[data-ready]');
      assert.equal(await page.inputValue('[data-code]'), `${task.program}# 3\n`, 'the program is kept');
      assert.equal(await page.locator('.answer').isVisible(), true);
      await page.getByRole('button', {name: 'Start this task again'}).click();
      assert.equal(await page.inputValue('[data-code]'), task.program);
      assert.equal(await page.locator('.answer').isVisible(), false);
      await context.close();
    });
    await check('a project: each step begins with the program that passed, three wrong tries offer the answer, and the home row counts the steps', async () => {
      const {page, context, go, errors} = await open(live), [project] = COURSE.projects, {steps} = project, ask = page.getByRole('button', {name: 'Show the answer'});
      const hint = () => page.locator('[data-fix-feedback]').innerText(), state = async () => { await go(''); return page.locator(`[data-project="${project.key}"] [data-state]`).innerText(); };
      assert.equal(await state(), 'Optional');
      await go(`${project.key}/`);
      assert.equal(await page.locator('[data-project-steps] [aria-current=step]').innerText(), `${steps[0].title}`);
      await run(page);
      assert.match(await hint(), /^Not right yet\.\s+Every pixel of out is 0/);
      for (const n of [1, 2, 3]) { assert.equal(await ask.isVisible(), false); await page.fill('[data-code]', `${steps[0].program}# ${n}\n`); await run(page); }
      await ask.click();
      assert.match(await page.locator('[aria-label="The answer"]').innerText(), /one program that passes step 1[^]*out\[r, c\] = a\[r, c\]/);
      await page.fill('[data-code]', steps[0].answer); await run(page);
      assert.match(await hint(), /^Step 1 done\./);
      assert.equal(await state(), '1 of 5 steps done');
      await go(`${project.key}/`);
      await page.click('[data-next-step]');
      assert.equal(await page.inputValue('[data-code]'), steps[0].answer, 'step 2 begins with the program that passed');
      assert.equal(await ask.isVisible(), false, 'a new step starts without wrong tries');
      assert.equal(await page.locator('#project-step-2 [data-code]').count(), 1, 'the program stands in step 2');
      for (const [i, {answer}] of steps.entries()) if (i) {
        await page.fill('[data-code]', answer); await run(page);
        if (i < steps.length - 1) await page.click('[data-next-step]');
      }
      assert.match(await hint(), /^Your program is right\./);
      assert.equal(await page.locator('[data-done]').isVisible(), true);
      assert.equal(await state(), 'Done');
      await go(`${project.key}/`);
      await page.getByRole('button', {name: 'Start this project again'}).click();
      assert.equal(await page.inputValue('[data-code]'), steps[0].program);
      assert.equal(await state(), 'Optional');
      assert.deepEqual(errors, []);
      await context.close();
    });
    await check('the slow kernel: the given program is refused, every answer passes, and the counts below Output show each step', async () => {
      const {page, context, go, errors} = await open(live), project = COURSE.projects.find(({id}) => id === 'slow-kernel'), {steps} = project;
      const hint = () => page.locator('[data-fix-feedback]').innerText();
      await go(`${project.key}/`);
      await run(page);
      assert.match(await hint(), /^Not right yet\.\s+Start 2 blocks of 32 threads/);
      for (const [i, {answer}] of steps.entries()) {
        await page.fill('[data-code]', answer); await run(page);
        assert.match(await hint(), i < steps.length - 1 ? new RegExp(`^Step ${i + 1} done\\.`) : /^Your program is right\./);
        // What the simulated GPU counted, for each line of the kernel, with the columns of this step.
        assert.equal(await page.locator('[data-counts]').isVisible(), true, `step ${i + 1}`);
        assert.ok(await page.locator('[data-counts] .counts-table tbody tr').count() >= 4, `step ${i + 1}`);
        if (i < steps.length - 1) await page.click('[data-next-step]');
      }
      assert.deepEqual(errors, []);
      await context.close();
    });
    // CDG-203: step 3 of these lessons draws the learner's own run, never a stored one.
    await check('step 3 draws the learner\'s run of the program in step 2, and words before it', async () => {
      // At 320 px, the narrowest phone, where the words in a picture are smallest.
      const {page, context, errors, go} = await open(live, {viewport: {width: 320, height: 700}});
      const {time, MODEL} = await import('../content/timeline.mjs');
      // A time as a place's words write it, in µs.
      const us = words => Number(words.replace(/,/g, '').split(' ')[0]) * (words.endsWith('ms') ? 1000 : 1);
      const near = (got, want, most, what) => assert.ok(Math.abs(got - want) <= most, `${what}: ${got}, and ${want} from elsewhere`);
      const after = (words, before) => us(new RegExp(`${before} ([\\d.,]+ (?:µs|ms))`).exec(words)[1]);
      // The numbers of "In your run" against what does not come from the same reading of the run: the times that
      // Output printed, the total below Output, and the model's declared numbers.
      const linked = (ms, bytes) => MODEL.copy_cost_us + bytes / (MODEL.link_gbps * 1000);
      const INDEPENDENT = {
        'many-copies': (says, run, [hundred, one]) => {
          near(after(says[1], 'end at'), hundred, 1, 'the 100 copies');
          near(after(says[2], 'work took') + after(says[2], 'the copy'), one, 2, 'the one copy');
          assert.match(says[3], new RegExp(`In your run: ${hundred} µs and ${one} µs\\.$`));
        },
        'copy-once': (says, run) => {
          near(after(says[0], 'crossing'), linked(0, 131072), 1, 'one crossing of 128 KB');
          near(after(says[0], 'copy took'), 131072 / (MODEL.pageable_gbps * 1000), 1, 'the CPU’s copy of 128 KB');
          near(after(says[2], 'it took'), run.total / 8, 1, 'one round of eight');
          near(after(says[4], 'It takes'), 2 * (linked(0, 131072) + 131072 / (MODEL.pageable_gbps * 1000)) + 8 * MODEL.kernel_us, 1, 'the work with one copy each way');
        },
        'how-small': (says, run, [hundred, one]) => {
          near(after(says[0], 'it took'), hundred + one, 2, 'this run');
          near(after(says[1], 'In your run:'), hundred, 0, 'the 100 copies');
          near(after(says[2], 'In your run:'), one, 0, 'the one copy');
          near(after(says[3], 'the run takes'), after(says[0], 'it took') + 101 * 20, 10, 'the run at 20 µs');
        },
      };
      const small = () => page.locator('.map-picture svg').evaluateAll(svgs => svgs.flatMap(svg => [...svg.querySelectorAll('text')].filter(node => node.textContent.trim()).map(node => [node.textContent, parseFloat(getComputedStyle(node).fontSize) * svg.getScreenCTM().a])).filter(([, size]) => size < 11));
      const rects = where => page.locator(`${where} svg rect`).evaluateAll(nodes => nodes.map(node => [node.getAttribute('x'), node.getAttribute('width'), node.getAttribute('class').replace(' is-later', '')]));
      const dots = where => page.locator(`${where} svg circle`).evaluateAll(nodes => nodes.map(node => [node.getAttribute('cx'), node.getAttribute('cy'), node.getAttribute('class')]));
      const say = async () => (await page.locator('.map-say').innerText()).replace(/\s+/g, ' ').replace(/^Lines? [\d to]+: /, '');
      for (const lesson of lessons.filter(unit => unit.map.live)) {
        await go(`${lesson.key}/`); await page.check(`input[value=${lesson.right}]`); await step(page, 'run'); await run(page);
        const run1 = await page.locator('.map').evaluate(node => node.run);
        // The run is the one below Output: the same total, and the same bars or dots.
        assert.equal(run1.vary ? `${run1.vary.values.length} values` : `${time(run1.total)} in the model`, (await page.locator('[data-counts] .timeline-total').allTextContents())[0], lesson.id);
        assert.equal(run1.output.trim(), (await text(page, 'output')).trim(), lesson.id);
        await step(page, 'why');
        const counts = lesson.timeline.cards.findIndex(({picture}) => picture === (run1.vary ? 'vary' : 'rows')), card = `[data-counts] .counts-card:nth-child(${counts + 1})`;
        const says = [];
        for (const [at, place] of lesson.places.entries()) {
          if (at) await page.click('.map-next');
          says.push(await say());
          assert.equal(says.at(-1), untagged(place.say + (place.ran ? ` ${place.ran(run1)}` : '')), `${lesson.id} ${at + 1}`);
          assert.deepEqual(await small(), [], `${lesson.id} ${at + 1}: words under 11 px`);
          assert.equal(await page.locator('.map-picture .map-wait').count(), 0, `${lesson.id} ${at + 1}`);
          if (place.data) {
            // A comparison: a changed copy of the program, run after the learner's run, on the same scale.
            const other = run1.compare[place.data];
            assert.ok(other && other.total < run1.total, `${lesson.id}: ${place.data}`);
            assert.equal(await page.locator('.map-picture svg rect').count(), Object.values(other.rows).flat().length, lesson.id);
          } else if (run1.vary) {
            if (place.upto === run1.vary.values.length) assert.deepEqual(await dots('.map-picture'), await dots(card), `${lesson.id} ${at + 1}`);
          } else assert.deepEqual(await rects('.map-picture'), await rects(card), `${lesson.id} ${at + 1}`);
        }
        INDEPENDENT[lesson.id](says, run1, [...run1.output.matchAll(/: (\d+) µs$/mg)].map(([, n]) => Number(n)));
        // After a run of a changed program, step 3 says nothing about the earlier run of the given one.
        const back = async name => { await page.click(`[data-step=${name}] .step-title button`); await rest(page); };
        await back('run'); await page.fill('[data-code]', `${lesson.program}# changed\n`); await run(page); await back('why');
        assert.equal(await page.locator('.map-picture .map-wait').innerText(), WAIT, `${lesson.id}: after a changed program`);
        assert.doesNotMatch(await say(), /In your run/, `${lesson.id}: after a changed program`);
        await back('run'); await page.fill('[data-code]', lesson.program); await run(page); await back('why');
        assert.equal(await page.locator('.map-picture .map-wait').count(), 0, `${lesson.id}: the given program again`);
        // A changed program that the page does not run leaves the words too.
        const refused = `${lesson.program}\n@cuda.jit\ndef bad(a):\n    s = cuda.shared.array(32, np.float32)\n    t = cuda.threadIdx.x\n    s[t] = a[t]\n\nbad[1, 512](cuda.to_device(np.ones(512, np.float32)))\n`;
        await back('run'); await page.fill('[data-code]', refused); await run(page);
        assert.match(await text(page, 'status'), /^The program was not run\./, `${lesson.id}: refused`);
        await back('why');
        assert.equal(await page.locator('.map-picture .map-wait').innerText(), WAIT, `${lesson.id}: after a program that was not run`);
        assert.doesNotMatch(await say(), /In your run/, `${lesson.id}: after a program that was not run`);
        // A learner who comes back finds the words, and the line that says how to draw the picture.
        await page.reload(); await page.waitForSelector('html[data-ready]'); await rest(page);
        if (!await page.locator('.map').isVisible()) await step(page, 'why');
        assert.equal(await page.locator('.map-picture .map-wait').innerText(), WAIT, lesson.id);
        assert.equal(await page.locator('.map-picture svg').count(), 0, lesson.id);
        assert.equal(await say(), untagged(lesson.places[0].say), lesson.id);
      }
      assert.deepEqual(errors, []);
      await context.close();
    });
    // A comparison that fails leaves the learner's own run a success, and step 3 says so at its place.
    await check('step 3: a comparison that fails leaves the learner\'s run as it was', async () => {
      const {page, context, errors, go} = await open(live);
      const lesson = lessons.find(unit => unit.id === 'copy-once'), at = lesson.places.findIndex(place => place.data);
      // The changed copy of the program stops with an error at its first line.
      await page.route('**/content/where-the-time-goes/copy-once.mjs', async route => {
        const reply = await route.fetch(), body = await reply.text(), broken = body.replace("'d = cuda.to_device(x)\\n", "'raise RuntimeError(1)\\nd = cuda.to_device(x)\\n");
        assert.notEqual(broken, body);
        await route.fulfill({response: reply, body: broken});
      });
      await go(`${lesson.key}/`); await page.check(`input[value=${lesson.right}]`); await step(page, 'run'); await run(page);
      assert.equal(await text(page, 'status'), 'The program ran to its end. The page could not run the changed copy of the program for step 3.');
      assert.equal((await text(page, 'output')).trim(), '[8. 8. 8.]');
      const run1 = await page.locator('.map').evaluate(node => node.run);
      assert.deepEqual(run1.compare, {});
      await step(page, 'why');
      for (let i = 0; i < at; i++) await page.click('.map-next');
      assert.equal(await page.locator('.map-picture .map-wait').innerText(), 'The page could not run the changed copy of the program. Run the program in step 2 again.');
      assert.doesNotMatch(await page.locator('.map-say').innerText(), /It takes/);
      assert.deepEqual(errors, []);
      await context.close();
    });
    await check('feeding the GPU from a disk: the given program is too slow, every answer passes, and the timeline below Output shows each run', async () => {
      const {page, context, go, errors} = await open(live), project = COURSE.projects.find(({id}) => id === 'feed-from-disk'), {steps} = project;
      const hint = () => page.locator('[data-fix-feedback]').innerText();
      await go(`${project.key}/`);
      await run(page);
      assert.match(await hint(), /^Not right yet\.\s+Output is right, but the program takes 1\.3 ms in the model\. The goal is less than 800 µs\./);
      for (const [i, {answer}] of steps.entries()) {
        // In steps 3 and 4 a read without its wait, after a wait for the other stream, or into one buffer that both
        // streams use, stops the run with MissingWait from the runtime: the step is not done, and the timeline still shows.
        const racy = i === 2 ? [answer.replace('    s.synchronize()\n', ''), answer.replace('b = h[j]', 'b = h[0]'), answer.replace('    s.synchronize()', '    ss[0].synchronize()')]
          : i === 3 ? [answer.replace('    s.synchronize()\n', '')] : [];
        for (const source of racy) {
          assert.notEqual(source, answer, `step ${i + 1}`);
          await page.fill('[data-code]', source); await run(page);
          assert.match(await text(page, 'output'), /MissingWait: program\.py, lines \d+ and \d+: /, `step ${i + 1}`);
          assert.doesNotMatch(await hint(), /done\.|right\./, `step ${i + 1}`);
          assert.match(await hint(), /^Not right yet\.\s+The program ran to its end, but the runtime found a missing wait, not an error in Python\. Lines (\d+) and (\d+) use the same array, and nothing makes line \2 wait for line \1\./, `step ${i + 1}`);
          assert.equal(await page.locator('[data-counts]').isVisible(), true, `step ${i + 1}`);
        }
        await page.fill('[data-code]', answer); await run(page);
        assert.match(await hint(), i < steps.length - 1 ? new RegExp(`^Step ${i + 1} done\\.`) : /^Your program is right\./);
        // The timeline in the model, with its total, below Output.
        assert.equal(await page.locator('[data-counts]').isVisible(), true, `step ${i + 1}`);
        assert.match(await page.locator('[data-counts] .timeline-total').first().innerText(), / in the model$/, `step ${i + 1}`);
        if (i < steps.length - 1) await page.click('[data-next-step]');
      }
      assert.deepEqual(errors, []);
      await context.close();
    });
    await check('a loader for a model: the given program is too slow, every answer passes, a write without its wait is refused, and both pictures show each run', async () => {
      const {page, context, go, errors} = await open(live), project = COURSE.projects.find(({id}) => id === 'batch-loader'), {steps} = project;
      const hint = () => page.locator('[data-fix-feedback]').innerText();
      await go(`${project.key}/`);
      await run(page);
      assert.match(await hint(), /^Not right yet\.\s+Output is right, but the program takes 1\.07 ms in the model\. The goal is less than 600 µs\./);
      for (const [i, {answer}] of steps.entries()) {
        if (i === steps.length - 1) {
          // The runtime does not see the CPU write into a pinned buffer that a copy may still read, so the page looks for the wait.
          await page.fill('[data-code]', answer.replace('    s.synchronize()\n', '')); await run(page);
          assert.match(await hint(), /^Not right yet\.\s+The program is fast enough now\. Before the CPU writes the next batch into h\[j\], wait for its stream/);
        }
        await page.fill('[data-code]', answer); await run(page);
        assert.match(await hint(), i < steps.length - 1 ? new RegExp(`^Step ${i + 1} done\\.`) : /^Your program is right\./);
        // The timeline in the model and how busy each part was, with their totals, below Output.
        assert.deepEqual(await page.locator('[data-counts] .timeline-total').allTextContents(), Array(2).fill(['472 µs', '352 µs', '302 µs', '248 µs'][i] + ' in the model'), `step ${i + 1}`);
        if (i < steps.length - 1) await page.click('[data-next-step]');
      }
      assert.deepEqual(errors, []);
      await context.close();
    });
    await check('the project on two GPUs: the given program asks for GPU 1, every answer passes, and the home row says Done', async () => {
      const {page, context, go, errors} = await open(live), project = COURSE.projects.find(({id}) => id === 'blur-on-two-gpus'), {steps} = project;
      const hint = () => page.locator('[data-fix-feedback]').innerText();
      await go(`${project.key}/`);
      await run(page);
      assert.match(await hint(), /^Not right yet\.\s+In this step both GPUs work/);
      for (const [i, {answer}] of steps.entries()) {
        await page.fill('[data-code]', answer); await run(page);
        assert.match(await hint(), i < steps.length - 1 ? new RegExp(`^Step ${i + 1} done\\.`) : /^Your program is right\./);
        if (i < steps.length - 1) await page.click('[data-next-step]');
      }
      await go('');
      // Part 4 is closed on the home page, so its row's text is read without showing it.
      assert.equal(await page.locator(`[data-project="${project.key}"] [data-state]`).textContent(), 'Done');
      assert.deepEqual(errors, []);
      await context.close();
    });
    await check('the next characters: the given program is refused, every answer passes, and the wanted Output is text without a picture', async () => {
      const {page, context, go, errors} = await open(live), project = COURSE.projects.find(({id}) => id === 'next-characters'), {steps} = project;
      const hint = () => page.locator('[data-fix-feedback]').innerText();
      await go(`${project.key}/`);
      assert.equal(await page.locator('#project-step-1 figure').count(), 0);
      assert.equal(await page.locator('#project-step-1 .project-wanted').innerText(), steps[0].shows);
      await run(page);
      assert.match(await hint(), /^Not right yet\.\s+The pair t then h comes 3 times/);
      for (const [i, {answer}] of steps.entries()) {
        await page.fill('[data-code]', answer); await run(page);
        assert.match(await hint(), i < steps.length - 1 ? new RegExp(`^Step ${i + 1} done\\.`) : /^Your program is right\./);
        if (i < steps.length - 1) await page.click('[data-next-step]');
      }
      await go('');
      assert.equal(await page.locator(`[data-project="${project.key}"] [data-state]`).textContent(), 'Done');
      assert.deepEqual(errors, []);
      await context.close();
    });
    await check('errors: a word that Python does not know, and a line that it cannot read', async () => {
      const {page, context, go} = await open(live, {viewport: {width: 820, height: 1180}});
      await go(`${task.key}/`);
      await page.fill('[data-code]', task.program.replace('np.zeros', 'np.zeroes')); await run(page);
      assert.match(await text(page, 'output'), /^Line 20: AttributeError: /);
      assert.match(await text(page, 'fix-feedback'), /error at line 20/);
      assert.equal(await page.locator('.marker.is-error').count(), 1);
      await page.fill('[data-code]', task.program.replace('def brighten(a, out):', 'def brighten(a, out)')); await run(page);
      assert.match(await text(page, 'output'), /^Line 5: SyntaxError: /);
      await page.fill('[data-code]', task.program.replace('a[i]', 'b[i]')); await run(page);
      console.log(`     ${(await text(page, 'output')).trim().slice(0, 200)}`);
      assert.match(await text(page, 'output'), /NameError|TypingError|'b'/);
      await page.fill('[data-code]', solved(task.fix)); await run(page);
      assert.match(await text(page, 'fix-feedback'), /^Yes/);
      await context.close();
    });
    await check('Stop ends a program that never ends, and the next run works', async () => {
      const {page, context, errors, go} = await open(live);
      await go(`${task.key}/`);
      await page.fill('[data-code]', `${task.program}while True:\n    pass\n`); await page.click('[data-run]'); await page.waitForTimeout(6000);
      await page.click('[data-stop]'); await settled(page);
      assert.match(await text(page, 'status'), /^You stopped the program/);
      await page.fill('[data-code]', solved(task.fix)); await run(page);
      assert.match(await text(page, 'fix-feedback'), /^Yes/);
      // Another lesson while a program runs.
      const before = units[units.indexOf(task) - 1];
      await page.fill('[data-code]', 'while True:\n    pass\n'); await page.click('[data-run]'); await page.waitForTimeout(1500);
      await page.click('a[rel=prev]'); await arrived(page, before);
      await step(page, 'run'); await run(page);
      assert.equal((await text(page, 'output')).trim(), before.choices[before.right]);
      assert.deepEqual(errors, []);
      await context.close();
    });
    await check('a program that never ends is stopped after 20 seconds, and the next run works', async () => {
      const {page, context, go} = await open(live);
      await go(`${task.key}/`);
      await page.fill('[data-code]', 'while True:\n    pass\n'); await run(page);
      assert.match(await text(page, 'status'), /ran for 20 seconds/);
      await page.fill('[data-code]', solved(task.fix)); await run(page);
      assert.match(await text(page, 'fix-feedback'), /^Yes/);
      await context.close();
    });
    await check('nothing of the runtime loads before the introduction is closed, and the introduction has every warning and link', async () => {
      const {page, context, go} = await open(live, {intro: true, viewport: {width: 320, height: 568}}), seen = [];
      context.on('request', request => { if (!request.url().startsWith(live)) seen.push(request.url()); });
      await go(`${first.key}/`); await page.check('input[value=A]'); await step(page, 'run'); await page.waitForTimeout(1000);
      assert.deepEqual(seen, []);
      await page.click('[data-run]'); const intro = page.locator('#code-runner-intro-dialog'); await intro.waitFor();
      assert.equal(await page.locator('#runner-intro-warnings').innerText(), 'Use trusted code only. Keep secrets out of the guest.');
      await page.waitForFunction(() => document.querySelector('[data-intro-phase]').dataset.introPhase === 'done', null, {timeout: 60_000});
      const links = selector => page.$$eval(selector, nodes => nodes.map(node => node.href));
      assert.deepEqual(await links('[data-intro-sources] a'), await links('#source-and-licences a'));
      const {wide, twice, unnamed} = await page.evaluate(layout);
      assert.deepEqual([wide <= 0, twice, unnamed, await page.evaluate(contrast)], [true, [], 0, []]);
      await page.click('[data-intro-back]');
      assert.equal((await text(page, 'output')).trim(), first.choices[first.right]);
      assert.deepEqual(seen.filter(href => !href.includes('/runtime-gpu/')), []);
      await context.close();
    });
    await check('the simulated GPU gets ready while the learner reads, and then Run answers at once', async () => {
      const {page, context, go} = await open(live);
      await go(`${first.key}/`); await page.waitForTimeout(500);
      assert.equal(page.workers().length, 0, 'nothing starts before the learner does something');
      await page.check('input[value=A]');
      await page.waitForFunction(() => document.querySelector('#code-runner-open').dataset.runnerAvailability === 'ready', null, {timeout: 60_000});
      await page.waitForTimeout(3000); await step(page, 'run');
      const start = Date.now(); await run(page); const took = Date.now() - start;
      assert.ok(took < 1500, `${took} ms`);
      await context.close();
    });
    await check('a runtime that does not arrive is not the learner\'s mistake, and the next try works', async () => {
      const {page, context, go} = await open(live, {serviceWorkers: 'block'});
      page.setDefaultTimeout(150_000);
      await context.route(/runtime-gpu\/.*\.(wasm|gz|zip|data)/, route => route.abort());
      await go(`${task.key}/`); await run(page);
      assert.match(await text(page, 'status'), /^The simulated GPU did not arrive\. Check your connection/);
      assert.equal(await page.locator('[data-fix-feedback]').isVisible(), false);
      await context.unroute(/runtime-gpu\/.*\.(wasm|gz|zip|data)/);
      await page.fill('[data-code]', solved(task.fix)); await run(page);
      assert.match(await text(page, 'fix-feedback'), /^Yes/);
      await context.close();
    });
    await check('Code runner in the header stops the simulated GPU, and the next run starts it again', async () => {
      const {page, context, errors, go} = await open(live), panel = page.locator('#code-runner-dialog');
      await go(`${first.key}/`); await step(page, 'run'); await run(page); await rest(page);
      await page.click('#code-runner-open');
      assert.deepEqual(await page.evaluate(contrast), []);
      await panel.locator('[data-runner-free]').click(); await page.keyboard.press('Escape');
      await page.waitForFunction(() => document.querySelector('#code-runner-open').dataset.runnerAvailability !== 'ready');
      await run(page);
      assert.equal((await text(page, 'output')).trim(), first.choices[first.right]);
      assert.deepEqual(errors, []);
      await context.close();
    });
    await check('Settings asks again for the runtime\'s address when it did not arrive', async () => {
      const {page, context, go} = await open(live, {serviceWorkers: 'block'});
      let down = true;
      await context.route(/\/runtime\.json$/, route => down ? route.abort() : route.continue());
      await go(''); await page.click('#app-status-open'); await page.waitForSelector('#course-status:visible');
      assert.equal(await page.locator('#runtime-look').count(), 0);
      await page.keyboard.press('Escape'); down = false;
      await page.click('#app-status-open'); await page.waitForSelector('.runtime-storage-note:visible');
      await page.waitForSelector('#course-status', {state: 'hidden'});
      await context.close();
    });
    await check('only a learner who saved the course with an older version is offered the new one after a run', async () => {
      const {page, context, errors, go} = await open(live), offer = page.locator('.runtime-offer');
      await go(`${task.key}/`); await page.waitForFunction(() => window.courseCopyReady);
      await run(page); await page.waitForTimeout(3000);
      assert.equal(await offer.count(), 0);
      await page.evaluate(async () => {
        localStorage.setItem('gpu-python-lab:runtime:saved', JSON.stringify({version: 'v0.0.1', sets: ['core']}));
        for (const name of await caches.keys()) if (name.includes('/runtime-')) await caches.delete(name);
      });
      await page.reload(); await page.waitForSelector("html[data-ready]"); await page.waitForFunction(() => window.courseCopyReady);
      await run(page); await offer.waitFor();
      assert.match(await offer.innerText(), /have a new version\. Update your saved course\?/);
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      await offer.getByRole('button', {name: 'Not now'}).click();
      await page.reload(); await page.waitForSelector("html[data-ready]"); await page.waitForFunction(() => window.courseCopyReady);
      await run(page); await page.waitForTimeout(3000);
      assert.equal(await offer.count(), 0, 'one answer is enough');
      assert.deepEqual(errors, []);
      await context.close();
    });
    await check('Settings shows the files that the browser keeps, and removes them', async () => {
      const {page, context, errors, go} = await open(live), says = words => page.waitForFunction(source => new RegExp(source).test(document.getElementById('app-status-dialog').innerText), words);
      await go(`${task.key}/`); await run(page); await page.waitForTimeout(4000);
      await page.click('#app-status-open'); await page.click('#runtime-look'); await says('This course is not saved on this device'); await says('Kept from your visits: \\d+(\\.\\d)? MB');
      assert.doesNotMatch((await page.locator('#app-status-dialog').innerText()).replace(/Source of.*/g, ''), /Linux|undefined/);
      assert.ok(await page.locator('#app-status-dialog').evaluate(node => node.scrollWidth <= node.clientWidth));
      assert.deepEqual(await page.evaluate(contrast), []);
      await page.click('#runtime-remove'); await page.click('#runtime-confirm-remove'); await says('The files were removed');
      await page.keyboard.press('Escape'); await page.fill('[data-code]', solved(task.fix)); await run(page);
      assert.match(await text(page, 'fix-feedback'), /^Yes/);
      assert.deepEqual(errors, []);
      await context.close();
    });
    await check('work in another tab is not written over', async () => {
      const {page, context, go} = await open(live), other = await context.newPage();
      await go(`${second.key}/`); await other.goto(`${live}${second.key}/`); await other.waitForSelector('html[data-ready]');
      await other.evaluate(key => localStorage.setItem(`gpu-python:lesson:${key}`, JSON.stringify({done: true, answered: true, choice: 'B', step: 'fix'})), second.key);
      await page.waitForFunction(() => !document.querySelector('[data-done]').hidden);
      await page.click('[data-step=read] .step-title button').catch(() => {}); await rest(page);
      assert.equal(await page.evaluate(key => JSON.parse(localStorage.getItem(`gpu-python:lesson:${key}`)).done, second.key), true);
      await context.close();
    });
    await check('Manuals: the calls of the lesson, all calls, the button in step 4, and every example runs as it says', async () => {
      const {CALLS, REFERENCE} = await import('../content/manuals.mjs');
      const {page, context, go} = await open(live, {viewport: {width: 390, height: 844}});
      const panel = page.locator('#manuals-dialog'), shown = () => panel.locator('.manuals-call').evaluateAll(nodes => nodes.map(node => node.dataset.call));
      await go(''); await page.click('#manuals-open');
      assert.equal((await shown()).length, CALLS.length, 'the home page shows all calls');
      await page.keyboard.press('Escape');
      await go(`${second.key}/`); await page.click('#manuals-open');
      assert.deepEqual(await shown(), REFERENCE.lessons[second.key]);
      assert.deepEqual(await page.evaluate(contrast), []);
      await page.keyboard.press('Escape');
      // Another lesson in the same window has its own calls.
      await page.click(`.pager a[href*="${first.id}"]`); await page.waitForFunction(name => document.querySelector(`article[data-lesson="${name}"][data-ready]`), first.key);
      await page.click('#manuals-open'); assert.deepEqual(await shown(), REFERENCE.lessons[first.key]); await page.keyboard.press('Escape');
      await step(page, 'run'); await run(page); await step(page, 'why');
      await page.locator('.map-skip button').evaluate(node => node.scrollIntoView({block: 'start'})); const before = await page.evaluate(() => scrollY);
      await page.click('.map-skip button');
      assert.ok(Math.abs(await page.evaluate(() => scrollY) - before) <= 2, 'Skip does not move the page');
      assert.ok(await page.locator('.map-all summary').evaluate(node => { const box = node.getBoundingClientRect(); return node === document.activeElement && box.top >= 0 && box.bottom <= innerHeight; }), 'the focus is in view after Skip');
      assert.ok(await page.locator('.map-all').isVisible(), 'a learner who skips can read what each line does');
      await page.reload(); await page.waitForSelector('article[data-ready]');
      assert.ok(await page.locator('.lesson-try').isVisible(), 'after a reload the text below the picture is still there');
      await step(page, 'fix'); await page.click('[data-open-manuals]');
      assert.ok((await panel.boundingBox()).y >= 0 && await panel.evaluate(node => node.matches(':popover-open')));
      await page.keyboard.press('Escape');
      for (const {id, trial, shows} of CALLS) { await page.fill('[data-code]', trial + '\n'); await run(page); assert.equal((await text(page, 'output')).trim(), shows, id); }
      // help() shows an entry's own words first, then Numba's (content/manuals.mjs, HELP), with the hint as typed.
      const {HELP} = await import('../content/manuals.mjs');
      for (const {id, inHelp, helpAs, what} of HELP ? CALLS.filter(({inHelp}) => inHelp) : []) {
        await page.fill('[data-code]', `from numba import cuda\nhelp(${helpAs ?? inHelp})\n`); await run(page);
        const shown = await text(page, 'output');
        assert.ok(shown.includes(what) && shown.indexOf(what) < shown.indexOf("Numba's own description:"), id);
      }
      await context.close();
    });
    await check('the keyboard alone does a lesson, and focus always shows', async () => {
      const {page, context, go} = await open(live, {viewport: {width: 1280, height: 800}});
      await go(`${second.key}/`);
      const reach = async (selector, key = 'Tab') => {
        for (let i = 0; i < 40; i++) {
          await page.keyboard.press(key);
          const [is, shows] = await page.evaluate(name => { const node = document.activeElement, style = getComputedStyle(node.matches('textarea') ? node.parentElement : node); return [node.matches(name), style.outlineStyle !== 'none' && parseFloat(style.outlineWidth) >= 2]; }, selector);
          assert.ok(shows, `focus does not show on the way to ${selector}`);
          if (is) return;
        }
        throw Error(`${key} does not reach ${selector}`);
      };
      await reach('input[type=radio]'); await page.keyboard.press('ArrowDown');
      await reach('[data-next=run]'); await page.keyboard.press('Enter'); await rest(page);
      await reach('[data-run]', 'Shift+Tab'); await page.keyboard.press('Enter'); await settled(page); await rest(page);
      await reach('[data-next=why]'); await page.keyboard.press('Enter'); await rest(page);
      await reach('.map-steps button:last-of-type'); await page.keyboard.press('Enter');
      assert.ok(await page.evaluate(() => document.activeElement.matches('.map-steps button')));
      await reach('.map-skip button'); await page.keyboard.press('Enter');
      assert.ok(await page.evaluate(() => document.activeElement.matches('.map-all summary')));
      await reach('[data-next=fix]'); await page.keyboard.press('Enter'); await rest(page);
      assert.deepEqual(await main(page), ['Run and check']);
      await context.close();
    });
    await check('the last page of each chapter asks what was unclear, and for a star once every part is done', async () => {
      const {page, context, go} = await open(plain);
      for (const chapter of COURSE.chapters) {
        const parts = chapter.units, last = parts.at(-1), star = page.locator('.chapter-star');
        await go(`${chapter.folder}/${last.folder}/`); await page.waitForSelector('.chapter-end');
        assert.equal(await star.isVisible(), false, chapter.folder);
        const form = new URL(await page.locator('.chapter-end > p a').getAttribute('href'));
        assert.equal(form.origin + form.pathname, 'https://github.com/snowch-labs/gpu-python-lab/issues/new');
        assert.equal(form.searchParams.get('chapter'), `Chapter ${chapter.number}: ${chapter.title}`);
        const done = keys => page.evaluate(keys => { for (const key of keys) localStorage.setItem('gpu-python:lesson:' + key, '{"done":true}'); }, keys);
        await done(parts.slice(1).map(part => part.key)); await page.reload(); await page.waitForSelector('.chapter-end');
        assert.equal(await star.isVisible(), false, `${chapter.folder}: one part is left`);
        await done([parts[0].key]); await page.reload(); await page.waitForSelector('.chapter-end');
        // Two chapters at the most.
        assert.equal(await star.isVisible(), chapter.number <= 2, chapter.folder);
        await go(`${chapter.folder}/${parts[0].folder}/`);
        assert.equal(await page.locator('.chapter-end').count(), 0, 'only the last page asks');
      }
      await context.close();
    });
    await check('the question about a star comes at once when the last part of a chapter is done', async () => {
      const {page, context, go} = await open(live);
      const parts = COURSE.chapters[0].units, last = parts.at(-1);
      await go('');
      await page.evaluate(keys => { for (const key of keys) localStorage.setItem('gpu-python:lesson:' + key, '{"done":true}'); }, parts.slice(0, -1).map(part => part.key));
      await go(`${last.key}/`); await page.waitForSelector('.chapter-end');
      await page.fill('[data-code]', solved(last.fix)); await run(page);
      assert.equal(await page.locator('.chapter-star').isVisible(), true);
      await context.close();
    });
    await check('a browser that keeps nothing says so', async () => {
      const {page, context, go} = await open(live);
      await page.addInitScript(() => { Storage.prototype.setItem = () => { throw Error('blocked'); }; });
      await go(`${first.key}/`); await page.check('input[value=A]');
      assert.match(await text(page, 'storage'), /does not keep your changes/);
      await context.close();
    });
  }
  await browser.close();
  console.log(failed ? `${failed} failed` : 'all passed');
  process.exitCode = failed ? 1 : 0;
})().catch(error => { console.error(error); process.exitCode = 1; }).finally(() => { for (const child of servers) child.kill(); });
