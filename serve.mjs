// SPDX-License-Identifier: MIT
// node serve.mjs [--port N] [--release DIR]: builds the site and serves it on this
// computer, at the address it has on GitHub Pages. With --release the pages can run
// programs: DIR is a runtime release that was built but not published, the output folder
// of runtime-gpu's tools/release/make.py. Its files stay outside this repository.
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {parseArgs} from 'node:util';
import {build, rehearsal} from './build.mjs';

const {values: {port, release}} = parseArgs({options: {port: {type: 'string', default: '8347'}, release: {type: 'string'}}});
const types = {'.html': 'text/html; charset=utf-8', '.mjs': 'text/javascript', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json',
  '.wasm': 'application/wasm', '.svg': 'image/svg+xml', '.txt': 'text/plain; charset=utf-8'};
const COURSE = '/gpu-python-lab/', RUNTIME = '/runtime-gpu/', origin = `http://127.0.0.1:${port}`;
const site = fs.mkdtempSync(path.join(os.tmpdir(), 'gpu-site-')), own = {};
if (release) {
  const trial = rehearsal(release);
  build(site, trial);
  trial.done();
  // The one thing that differs from the published site: the runtime is on this computer.
  own[COURSE + 'runtime.json'] = {runtimes: [{...trial.pin.runtimes[0], runtime_url: `${origin}${RUNTIME}${trial.version}/`}]};
  own[RUNTIME + 'status.json'] = {versions: {[trial.version]: {state: 'hosted'}}};
} else build(site);
process.on('exit', () => fs.rmSync(site, {recursive: true, force: true}));
for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => process.exit(0));

http.createServer((request, response) => {
  const send = (type, body) => response.writeHead(200, {'content-type': type, 'content-length': body.length, 'cache-control': 'no-cache'}).end(body);
  const name = decodeURIComponent(new URL(request.url, origin).pathname);
  if (own[name]) return send(types['.json'], Buffer.from(JSON.stringify(own[name])));
  if (name === '/') return response.writeHead(302, {location: COURSE}).end();
  const [prefix, folder] = release && name.startsWith(RUNTIME) ? [RUNTIME, path.resolve(release, 'site/runtime-gpu')] : [COURSE, site];
  let file = path.join(folder, name.slice(prefix.length));
  if (file.endsWith('/') || name === prefix) file = path.join(file, 'index.html');
  if (!name.startsWith(prefix) || !file.startsWith(folder + path.sep) || !fs.existsSync(file)) return response.writeHead(404).end('Not found');
  if (fs.statSync(file).isDirectory()) return response.writeHead(301, {location: name + '/'}).end();
  send(types[path.extname(file)] ?? 'application/octet-stream', fs.readFileSync(file));
}).listen(Number(port), '127.0.0.1', () => console.log(`${origin}${COURSE}${release ? '' : ' (no runtime: programs cannot run)'}`));
