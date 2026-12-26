// SPDX-License-Identifier: MIT
// Runs before the page is drawn, so a theme that was chosen in Settings never flashes.
// It also opens the Source and licences line at the end of the page for each link to it.
(() => {
  // The page of rules hides the rules of lessons ahead. With scripts it waits to be drawn until it knows which.
  document.documentElement.classList.add('has-js');
  // If the course's script cannot run, every rule shows once the page has loaded.
  addEventListener('load', () => document.querySelector('[data-rules-list]')?.classList.add('is-ready'));
  try {
    const saved = localStorage.getItem('gpu-python:theme');
    if (saved === 'dark' || saved === 'light') document.documentElement.dataset.theme = saved;
  } catch { /* Follow the device. */ }
  const line = () => document.querySelector('.source-details');
  const reveal = () => {
    line().open = true;
    line().scrollIntoView({block: 'start'});
    document.getElementById('source-and-licences').focus({preventScroll: true});
  };
  addEventListener('click', event => {
    const link = event.target.closest?.('a[href="#source-and-licences"]');
    if (!link || event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    // The address stays: in a lesson it names the step.
    event.preventDefault();
    link.closest('[popover]')?.hidePopover?.();
    reveal();
  });
  addEventListener('DOMContentLoaded', () => { if (location.hash === '#source-and-licences') reveal(); });
  // On paper it is open.
  let closed = false;
  addEventListener('beforeprint', () => { closed = !line().open; line().open = true; });
  addEventListener('afterprint', () => { if (closed) line().open = false; });
})();
