// SPDX-License-Identifier: MIT
// The shared header on every page: Settings, and the look of the controls beside it.
// machine.mjs adds Code runner on the pages that run programs.
import {mountCourseReset} from './shell/course-reset.mjs';
import {mountHeaderControls} from './shell/header-controls.mjs';
import {mountManuals} from './shell/manuals.mjs';
import {mountWorkFile} from './shell/work-file.mjs';
import {isWork} from './records.mjs';
import {REFERENCE} from '../content/manuals.mjs';

mountHeaderControls({themeKey: 'gpu-python:theme'});
// The Numba, NumPy and Python pages the course ships (manuals/): an entry with a page opens it whole in the
// panel, with its licence at the end. A lesson keeps the pages its entries name for use without a
// connection; the other pages are read when they are opened (keepAll is off).
mountManuals({appId: 'gpu-python-lab', reference: REFERENCE, headerTargets: ['.header-actions'], getRoute: () => document.querySelector('article[data-lesson]')?.dataset.lesson ?? '',
  set: {url: new URL('../manuals/', import.meta.url), keepAll: false, groups: [
    ['Numba', page => page.package === 'numba'], ['NumPy', page => page.package === 'numpy'], ['Python', page => page.package === 'cpython']]}});
// Shown only while the part that saves the course cannot be loaded.
const missing = document.createElement('p');
missing.id = 'course-status';
missing.hidden = true;
missing.setAttribute('role', 'status');
missing.textContent = 'This course cannot be saved now. Check your connection, and then open Settings again.';
document.getElementById('settings-course-rows').append(missing);
const panel = document.getElementById('app-status-dialog');
const parts = count => count === 1 ? '1 lesson or task' : `${count} lessons and tasks`;
mountWorkFile({appId: 'gpu-python-lab', name: 'GPU Programming in Python', isWork, after: '#course-status',
  workKept: () => !document.querySelector('main [data-storage].is-problem'), text: {
    exported: (file, count) => `Look in your downloads for the file ${file}. It has your work in ${parts(count)}.`,
    question: (both, more) => `Your work here and in the file is different in ${parts(both)}. Which do you want to keep? If you use the work in the file, your work here in ${both === 1 ? 'that part of the course' : 'those parts of the course'} is lost.` +
      (more ? ` The file also has work in ${parts(more)} that you have not started here. It comes in either way.` : ''),
    imported: count => `The work in ${parts(count)} came in from the file.`,
  }});
const showSave = () => import('./kept.mjs').then(({showKept}) => showKept()).catch(() => false).then(here => {
  missing.hidden = here;
  // Next to the line on clearing the site's data.
  if (here) panel.querySelector('.runtime-storage-note').after(document.getElementById('work-file'));
});
showSave();
new MutationObserver(() => { if (panel.open && !missing.hidden) showSave(); }).observe(panel, {attributes: true, attributeFilter: ['open']});
mountCourseReset({appId: 'gpu-python-lab', name: 'GPU Programming in Python', isWork, before: null, home: new URL('../', import.meta.url).href, text: {
  question: (name, count) => `Start ${name} again? This clears your programs, your answers and the done marks in ${count === 1 ? '1 lesson or task' : `${count} lessons and tasks`}. ` +
    'Your settings and other courses stay.',
}});
