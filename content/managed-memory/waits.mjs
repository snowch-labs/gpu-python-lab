// SPDX-License-Identifier: MIT
// The CPU must wait for the GPU before it uses a managed array that a kernel may still use. The
// runtime does not find a missing wait of this kind, and the simulated GPU runs each kernel to its end
// at once, so Output looks right without it. The programs of this chapter print managed arrays: this
// finds a print that comes after a launch with no wait in between, also in the next round of a loop.
// It finds a read or a write of a managed array on the CPU in the same way. It gives the reason as a
// `refuse` text, or ''.
// A copy back to the CPU waits for the GPU too. Comments are left out first.
const LAUNCH = /^\s*\w+\[[^\]]+\]\(/, WAIT = /\.synchronize\(\)|\.copy_to_host\(/, PRINT = /^\s*print\(/;
const indent = line => line.length - line.trimStart().length;
export function unwaited(source) {
  const text = source.replace(/#.*$/gm, ''), lines = text.split('\n');
  // A line counts when it prints or uses a managed array on the CPU, or any print when the program names
  // no managed array. A launch and a wait are not uses.
  const names = [...text.matchAll(/^\s*(\w+)\s*=\s*cuda\.managed_array\(/gm)].map(([, name]) => name);
  const named = line => names.some(name => new RegExp(`\\b${name}\\b`).test(line));
  const prints = line => PRINT.test(line) && (!names.length || named(line));
  const uses = line => prints(line) || (!LAUNCH.test(line) && !WAIT.test(line) && named(line) && !/cuda\.managed_array\(/.test(line));
  const said = number => PRINT.test(lines[number - 1])
    ? `Line ${number} prints on the CPU while a kernel may still use the managed array. The runtime does not find this, and Output looks right here. On a real GPU the CPU may read old values. Let the CPU wait for the GPU first.`
    : `Line ${number} uses the managed array on the CPU while a kernel may still use it. The runtime does not find this, and Output looks right here. On a real GPU the CPU and the kernel may see each other’s values half done. Let the CPU wait for the GPU first.`;
  // A launch may go on over more lines, until its brackets close. Those lines are part of the launch.
  const open = line => (line.match(/[([]/g) ?? []).length - (line.match(/[)\]]/g) ?? []).length;
  let depth = 0;
  const launches = lines.map(line => { const part = depth > 0 || LAUNCH.test(line); depth = part ? Math.max(0, depth + open(line)) : 0; return part; });
  // In the order of the lines.
  let busy = false;
  for (const [i, line] of lines.entries()) {
    if (launches[i]) busy = true;
    else if (WAIT.test(line) && !PRINT.test(line)) busy = false;
    else if (uses(line) && busy && !WAIT.test(line)) return said(i + 1);
  }
  // In a loop, a print before the launch reads what the launch of the round before may still use.
  for (const [i, line] of lines.entries()) {
    if (!/^\s*(for|while) .*:\s*$/.test(line)) continue;
    const body = [];
    for (const [j, inner] of lines.entries()) if (j > i) { if (inner.trim() && indent(inner) <= indent(line)) break; body.push([j, inner]); }
    const launch = body.findIndex(([j]) => launches[j]), print = body.findIndex(([j, inner]) => !launches[j] && uses(inner));
    if (launch >= 0 && print >= 0 && print < launch && !body.some(([, inner]) => WAIT.test(inner))) return said(body[print][0] + 1);
  }
  return '';
}
