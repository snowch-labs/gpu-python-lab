// SPDX-License-Identifier: MIT
// What is wrong with the shared memory of a program whose output is right: '' or the reason. The model
// GPU runs the threads so evenly that a missing barrier, or an array that is too small, may not show
// in Output. `threads` is the number of threads in a block, each with a place of its own.

// The value of a size such as 64, 2 * 32, 16 + 16, (64,) or 8192 // 128. Any other form, such as a name, gives null.
export function sizeOf(text) {
  const plain = text.trim().replace(/^\(([^()]*?),?\s*\)$/, '$1');
  if (!/^[\d_\s*/+]+$/.test(plain)) return null;
  const product = part => {
    const parts = part.split(/(\*|\/\/)/).map(word => word.trim());
    if (!parts.every((word, i) => i % 2 || /^\d[\d_]*$/.test(word))) return NaN;
    const numbers = parts.map(word => Number(word.replaceAll('_', '')));
    return parts.reduce((value, sign, i) => i % 2 ? sign === '*' ? value * numbers[i + 1] : Math.floor(value / numbers[i + 1]) : value, numbers[0]);
  };
  const size = plain.split('+').reduce((sum, part) => sum + product(part), 0);
  return Number.isFinite(size) ? size : null;
}
export function sharedFault(source, threads) {
  const code = source.replace(/#.*$/gm, ''), array = /^([ \t]*)(\w+)\s*=\s*cuda\.shared\.array\(\s*((?:\([^()]*\)|[^,()])+)\s*,/m.exec(code);
  // A program can also do without shared memory.
  if (!array) return '';
  const [, indent, name, places] = array, size = sizeOf(places);
  if (size !== null && size < threads) return `The ${threads} threads of a block each store a number in <code>${name}</code>, and it has only ${size} ${size === 1 ? 'place' : 'places'}. Then some threads store outside of it, and other data can be lost.`;
  const after = code.slice(array.index + array[0].length), use = new RegExp(`\\b${name}\\s*\\[`, 'g');
  // A barrier inside an if is no barrier for the whole block: it stands as far in as the array.
  const store = after.search(new RegExp(`\\b${name}\\s*\\[[^\\n]*\\]\\s*=[^=]`)), bar = after.search(new RegExp(`^${indent}cuda\\.syncthreads\\(\\s*\\)`, 'm'));
  const last = [...after.matchAll(use)].at(-1)?.index ?? -1;
  if (store >= 0 && last > store && !(bar > store && bar < last)) return `A thread reads a number that another thread stored in <code>${name}</code>. Between the store and the read, all threads of the block must wait at <code>cuda.syncthreads()</code>. Without it, a real GPU may read too early.`;
  if (size > threads) return `But each block asks for ${size} places of <code>${name}</code> and uses ${threads}. Let it ask for just as many as it uses.`;
  return '';
}

// A block with more threads than the shared array has places, when each thread stores in the place of its
// own number: such a store can stop the simulated GPU, so the page says so and does not run the program.
// It speaks only when the program shows this without doubt: '' or the reason.
export function outsideShared(source) {
  // Text between triple quotes is no program, and neither is a comment.
  const code = source.replace(/("""|''')[^]*?\1/g, '').replace(/#.*$/gm, '');
  for (const [, called, body] of code.matchAll(/^def (\w+)\(.*((?:\n(?:[ \t].*|[ \t]*(?=\n)))*)/gm)) {
    const array = /^([ \t]*)(\w+)\s*=\s*cuda\.shared\.array\(\s*((?:\([^()]*\)|[^,()])+)\s*,/m.exec(body), own = /^[ \t]*(\w+)\s*=\s*cuda\.threadIdx\.x[ \t]*$/m.exec(body);
    if (!array || !own || /\breturn\b/.test(body)) continue;
    const [, indent, name, places] = array, size = sizeOf(places);
    // The number of the thread, or the array, gets another value: then the place is not known.
    const set = word => [...body.matchAll(new RegExp(`(?<![\\w.\\]])${word}\\s*(?:,[^=\\n]*|(?:\\*\\*|\\/\\/|<<|>>|[-+*\\/%&|^]))?=(?!=)|\\bfor\\s[^\\n]*\\b${word}\\b[^\\n]*\\sin\\s|,\\s*${word}\\s*(?:,[^=\\n]*)?=(?!=)`, 'g'))].length;
    if (set(own[1]) > 1 || set(name) > 1) continue;
    if (size === null || !new RegExp(`^${indent}${name}\\s*\\[\\s*${own[1]}\\s*\\]\\s*=[^=]`, 'm').test(body)) continue;
    for (const [, threads] of code.matchAll(new RegExp(`^[ \\t]*${called}\\[[^,\\]\\n]+,([^\\]\\n]+)\\]\\s*\\(`, 'gm'))) {
      const count = sizeOf(threads);
      if (count > size) return `A block has ${count} threads, and <code>${name}</code> has ${size} ${size === 1 ? 'place' : 'places'}. Each thread stores in the place of its own number, so the threads from ${size} on store outside of the array. That can change other data or stop the GPU, so the page did not run the program. To store like this, a block needs a place in <code>${name}</code> for each of its threads.`;
    }
  }
  return '';
}
