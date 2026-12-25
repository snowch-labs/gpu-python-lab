// SPDX-License-Identifier: MIT
// Reads a kernel and says whether its barriers stand in the right places for one array.
// The simulated GPU runs the threads of a small block in step, so it often shows no fault
// when a barrier is missing. That is why the lessons read the program too.

const strip = source => source.replace(/#.*/g, '');
// The text of the kernel, without comments, and how far its first level is moved in.
function kernelOf(source) {
  const [, params = '', body = ''] = strip(source).match(/^@cuda\.jit[^\n]*\n+def \w+\(([^)]*)\)[^\n]*\n((?:[ \t]+[^\n]*\n|[ \t]*\n)*)/m) ?? [];
  return {params: params.split(',').map(name => name.trim()), body, level: body.match(/^([ \t]+)\S/m)?.[1].length ?? 4};
}
// The name of the shared array, or the name of a parameter by its place. So the learner may rename them.
export const sharedName = source => strip(source).match(/(\w+)\s*=\s*cuda\.shared\.array\(/)?.[1];
export const paramName = (source, place) => kernelOf(source).params[place];
// What the kernel does with the array, from top to bottom: W stores, A adds, R reads.
// B is a barrier at the first level, and b is one inside an if or a loop.
export function orderOf(source, name) {
  if (!name) return '';
  const {body, level} = kernelOf(source);
  const seen = new RegExp(`^([ \\t]+)cuda\\.syncthreads\\(\\s*\\)|cuda\\.atomic\\.add\\(\\s*${name}\\b|\\b${name}\\[[^\\]\\n]*\\]\\s*(\\+=|=(?!=))?`, 'gm');
  return [...body.matchAll(seen)].map(([all, space, sign]) => space ? (space.length > level ? 'b' : 'B') : /^cuda/.test(all) || sign === '+=' ? 'A' : sign ? 'W' : 'R').join('');
}
// Which barrier is missing or misplaced: 'inside', 'before-add', 'before-read', or '' when all is well.
export function barrierFault(source, name) {
  const order = orderOf(source, name);
  if (order.includes('b')) return 'inside';
  if (/WA/.test(order)) return 'before-add';
  return /[WA]R/.test(order) ? 'before-read' : '';
}
