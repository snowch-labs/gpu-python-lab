// SPDX-License-Identifier: MIT
// Every page loads this. Each page of the course is whole by itself. With scripts, a link to
// another page of the course puts that page's content in this window, so that the simulated GPU,
// which takes some seconds to start, stays for the next lesson. Any other link, and a page that
// does not come, is an ordinary page load.
import './header.mjs';
import {mountHome, showRules} from './home.mjs';
import {mountLesson} from './lesson.mjs';
import {mountProject} from './project.mjs';
import {available, mountRunner} from './machine.mjs';

const root = new URL('../', import.meta.url), WAIT = 8000;
let here = location.pathname, unmount = () => {}, newest = 0;
// The version of the course that a page was made with, from the address of its first script.
const version = page => page.querySelector('script[type=module][src]')?.getAttribute('src').split('?')[1], own = version(document);
const places = new Map();               // how far down each page was, for Back

// The rules of lessons ahead go before the page waits for the runtime, so they never show.
showRules();
const canRun = Boolean(await available());
document.documentElement.classList.toggle('can-run', canRun);
// The icon, the header and the footer stay, and their links have to work from every page.
for (const link of document.querySelectorAll('link[rel=icon], header a, footer a')) if (!link.getAttribute('href').startsWith('#')) link.href = link.href;

function mount() {
  const article = document.querySelector('article[data-lesson]');
  if (article && canRun) mountRunner();
  unmount = !article ? mountHome() : 'project' in article.dataset ? mountProject(article, {canRun}) : mountLesson(article, {canRun});
}
async function go(url, {push = true} = {}) {
  const turn = ++newest;
  let next;
  try {
    const reply = await fetch(url, {signal: AbortSignal.timeout(WAIT)});
    next = new DOMParser().parseFromString(await reply.text(), 'text/html');
    if (!reply.ok || !next.querySelector('main')) throw Error('This is no page of the course.');
  } catch {
    if (turn === newest) location.assign(url);
    return;
  }
  if (turn !== newest) return;
  // The course was updated after this window opened. The new page needs its own styles and scripts,
  // so the browser loads that page in full.
  if (version(next) !== own) return push ? location.assign(url) : location.reload();
  unmount();
  if (push) { places.set(here, scrollY); history.pushState(null, '', url); }
  here = location.pathname;
  const main = document.importNode(next.querySelector('main'), true);
  document.querySelector('main').replaceWith(main);
  document.title = next.title;
  mount();
  dispatchEvent(new Event('gpu-python-lab:lesson-changed'));
  const title = main.querySelector('h1');
  title.tabIndex = -1;
  title.focus({preventScroll: true});
  scrollTo({top: push ? 0 : places.get(here) ?? 0, behavior: 'instant'});
}
const isPage = url => url.origin === root.origin && url.pathname.startsWith(root.pathname) && url.pathname.endsWith('/') && !url.search;
addEventListener('click', event => {
  const link = event.target.closest?.('a[href]');
  if (!link || event.defaultPrevented || event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || link.target || link.hasAttribute('download')) return;
  const url = new URL(link.href);
  if (!isPage(url) || url.hash || url.pathname === here) return;
  event.preventDefault();
  go(url);
});
addEventListener('popstate', () => { if (location.pathname !== here) go(new URL(location.href), {push: false}); });
mount();
document.documentElement.dataset.ready = '';
