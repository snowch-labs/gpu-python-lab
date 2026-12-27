// SPDX-License-Identifier: MIT
// What is wrong with the shared memory of a program whose output is right: '' or the reason. The model
// GPU runs the threads so evenly that a missing barrier, or an array that is too small, may not show
// in Output. `threads` is the number of threads in a block, each with a place of its own.
export function sharedFault(source, threads) {
  const code = source.replace(/#.*$/gm, ''), array = /(\w+)\s*=\s*cuda\.shared\.array\(\s*\(?\s*(\w+)/.exec(code);
  // A program can also do without shared memory.
  if (!array) return '';
  const [, name, places] = array, size = Number(places.replaceAll('_', ''));
  if (size < threads) return `The ${threads} threads of a block each store a number in <code>${name}</code>, and it has only ${size} ${size === 1 ? 'place' : 'places'}. Then some threads store outside of it, and other data can be lost.`;
  const after = code.slice(array.index + array[0].length), use = new RegExp(`\\b${name}\\s*\\[`, 'g');
  const store = after.search(new RegExp(`\\b${name}\\s*\\[[^\\n]*\\]\\s*=[^=]`)), bar = after.search(/^ {4}cuda\.syncthreads\(\s*\)/m);
  const last = [...after.matchAll(use)].at(-1)?.index ?? -1;
  if (store >= 0 && last > store && !(bar > store && bar < last)) return `A thread reads a number that another thread stored in <code>${name}</code>. Between the store and the read, all threads of the block must wait at <code>cuda.syncthreads()</code>. Without it, a real GPU may read too early.`;
  if (size > threads) return `But each block asks for ${size} places of <code>${name}</code> and uses ${threads}. Let it ask for just as many as it uses.`;
  return '';
}
