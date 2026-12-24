// SPDX-License-Identifier: MIT
// The shared header on every page: Settings, and the look of the controls beside it.
// machine.mjs adds Code runner on the pages that run programs.
import {mountCourseReset} from './shell/course-reset.mjs';
import {mountHeaderControls} from './shell/header-controls.mjs';
import {isWork} from './records.mjs';

mountHeaderControls({themeKey: 'gpu-python:theme'});
const offline = document.createElement('section'), title = document.createElement('h3'), words = document.createElement('p');
title.textContent = 'Offline';
words.textContent = 'The lessons need a connection. This course cannot be saved on your device yet.';
offline.append(title, words);
offline.id = 'course-status';
document.getElementById('settings-course-rows').append(offline);
// What the browser keeps of the runtime. It is looked up only when Settings opens.
const panel = document.getElementById('app-status-dialog');
new MutationObserver(() => { if (panel.open) import('./kept.mjs').then(({showKept}) => showKept()).catch(() => { /* The words above stay. */ }); })
  .observe(panel, {attributes: true, attributeFilter: ['open']});
mountCourseReset({appId: 'gpu-python-lab', name: 'GPU Programming in Python', isWork, before: null, home: new URL('../', import.meta.url).href, text: {
  question: (name, count) => `Start ${name} again? This clears your programs, your answers and the done marks in ${count === 1 ? '1 lesson or task' : `${count} lessons and tasks`}. ` +
    'Your settings and other courses stay.',
}});
