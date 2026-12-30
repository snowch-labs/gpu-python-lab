// SPDX-License-Identifier: MIT
// The project of part 3. Four files go from the simulated disk to the GPU, and each step shortens
// the run in the modelled timeline: one copy for each file, pinned buffers, two streams, and the
// direct path. The times are the model's, from its declared numbers, never those of a real GPU.
import {keep} from '../timeline.mjs';

const HEAD = (direct = false) => `from numba import cuda
import numpy as np
${direct ? 'from course import model\nfrom course import read_into_gpu\n' : ''}
@cuda.jit
def scale(a):
    i = cuda.grid(1)
    if i < a.size:
        a[i] *= 2

n = 1 << 15
t = np.float32
for k in range(4):
    x = np.full(n, k, t)
    x.tofile(f'/disk/{k}.bin')
`;
const PRINT = `for v in r:
    print(int(v))
`;
const GIVEN = `${HEAD()}
m = n // 16
d = cuda.device_array(n, t)
r = np.zeros(4, t)
for k in range(4):
    name = f'/disk/{k}.bin'
    x = np.fromfile(name, t)
    for p in range(16):
        s = slice(p * m, p * m + m)
        d[s].copy_to_device(x[s])
    scale[128, 256](d)
    d[:1].copy_to_host(r[k:k + 1])
${PRINT}`;
const ONE_COPY = `${HEAD()}
d = cuda.device_array(n, t)
r = np.zeros(4, t)
for k in range(4):
    name = f'/disk/{k}.bin'
    x = np.fromfile(name, t)
    d.copy_to_device(x)
    scale[128, 256](d)
    d[:1].copy_to_host(r[k:k + 1])
${PRINT}`;
const PINNED = `${HEAD()}
d = cuda.device_array(n, t)
h = cuda.pinned_array(n, t)
r = cuda.pinned_array(4, t)
for k in range(4):
    name = f'/disk/{k}.bin'
    with open(name, 'rb') as f:
        f.readinto(h)
    d.copy_to_device(h)
    scale[128, 256](d)
    d[:1].copy_to_host(r[k:k + 1])
${PRINT}`;
const STREAMS = `${HEAD()}
two = range(2)
ss = [cuda.stream() for j in two]
d = [cuda.device_array(n, t)
     for j in two]
h = [cuda.pinned_array(n, t)
     for j in two]
r = cuda.pinned_array(4, t)
for k in range(4):
    j = k % 2
    s = ss[j]
    s.synchronize()
    name = f'/disk/{k}.bin'
    b = h[j]
    with open(name, 'rb') as f:
        f.readinto(b)
    g = d[j]
    g.copy_to_device(b, stream=s)
    scale[128, 256, s](g)
    p = r[k:k + 1]
    g[:1].copy_to_host(p, stream=s)
cuda.synchronize()
${PRINT}`;
const DIRECT = `${HEAD(true)}
model.direct_path = True
two = range(2)
ss = [cuda.stream() for j in two]
d = [cuda.device_array(n, t)
     for j in two]
r = cuda.pinned_array(4, t)
for k in range(4):
    j = k % 2
    s = ss[j]
    s.synchronize()
    name = f'/disk/{k}.bin'
    g = d[j]
    read_into_gpu(name, g)
    scale[128, 256, s](g)
    p = r[k:k + 1]
    g[:1].copy_to_host(p, stream=s)
cuda.synchronize()
${PRINT}`;
export const PROGRAMS = {GIVEN, ONE_COPY, PINNED, STREAMS, DIRECT};

const WANTED = [0, 2, 4, 6], OTHER = [2, 4, 6, 8];
const again = {find: /np\.full\(n, k, t\)/, put: 'np.full(n, k + 1, t)', wanted: OTHER,
  words: 'Output shows the wanted numbers, but not from the files. The page added 1 to every number in the files, and Output was wrong.'};
function explain(got) {
  if (got.length !== 4) return 'The page looks for four whole numbers in Output, one for each file. Leave the printing at the end as it is.';
  if (got.join() === '0,1,2,3') return 'Output shows the files before the kernel. Does <code>scale</code> run on each file, after it is on the GPU?';
  if (got.join() === '0,0,0,0') return 'Output shows only zeros. Does the first number of each file come back into its own place <code>r[k]</code>?';
  return `Output shows ${got.join(', ')}. File k holds k, and doubled it is 2k: 0, 2, 4 and 6.`;
}
// What every step keeps: the four files read whole, and four launches of scale.
const FILES = keep({readBytes: {min: 4 * 4 * (1 << 15)}, kernel: 4});
// Pinned memory, read from the run: every copy is between the GPU and pinned memory.
const pinned = reply => (reply?.timeline?.ops ?? []).some(op => op.kind === 'copy' && !op.pinned)
  ? 'A copy still goes to or from pageable memory. Make <code>h</code> and <code>r</code> with <code>cuda.pinned_array</code>.' : '';
// A read into a buffer that a copy in a stream may still be reading is a missing wait. The runtime
// sees it only for an array on the GPU, so for a pinned buffer the check reads the program, without
// its comments: the loop reads with the step's call, waits first for a stream that its work uses, and
// reads into a buffer of its own stream, h[j], not one buffer that both streams copy from.
// Step 2 teaches a read straight into the pinned buffer, with no NumPy array in between.
export const readsInto = source => /(?<!\w)readinto\(/.test(source.replace(/#.*$/gm, '')) ? '' : 'Read each file straight into the pinned buffer, with <code>f.readinto(h)</code>, so that no copy on the CPU comes first.';
const NO_WAIT = 'Before the CPU reads a file into a buffer, wait for the work of its stream that may still use that buffer: <code>s.synchronize()</code> before the read. The model does not see this mistake, so the time can look right while the program is wrong.';
export const waits = call => source => {
  const code = source.replace(/#.*$/gm, ''), read = code.search(new RegExp(`(?<!\\w)${call}\\(`));
  if (read < 0) return call === 'readinto' ? 'Read each file with <code>f.readinto(b)</code>, where <code>b</code> is the buffer of its stream, <code>h[j]</code>.' : 'Read each file straight into its GPU array with <code>read_into_gpu(name, g)</code>.';
  const before = code.slice(0, read), start = before.lastIndexOf('\nfor '), rest = code.slice(read).search(/\n(?=\S)/);
  const loop = code.slice(start, rest < 0 ? code.length : read + rest), head = code.slice(start, read);
  // A name set in the loop stands for what it was set to: after s = ss[j], s and ss[j] are one stream.
  const same = new Map([...loop.matchAll(/^\s*(\w+)\s*=\s*(\w+(?:\[\w+\])?)\s*$/gm)].map(([, name, value]) => [name, value]));
  const what = name => same.get(name) ?? name, NAME = '(\\w+(?:\\[\\w+\\])?)';
  const streams = new Set([new RegExp(`stream\\s*=\\s*${NAME}\\s*\\)`, 'g'), new RegExp(`,\\s*${NAME}\\s*\\]\\(`, 'g'), new RegExp(`copy_to_\\w+\\([^,()]+,\\s*${NAME}\\s*\\)`, 'g')]
    .flatMap(find => [...loop.matchAll(find)].map(match => what(match[1]))));
  const waited = [...head.matchAll(new RegExp(`${NAME}\\.synchronize\\(\\)`, 'g'))].map(match => what(match[1]));
  if (!waited.some(name => name === 'cuda' || streams.has(name))) return NO_WAIT;
  if (call !== 'readinto') return '';
  // With a list of streams, the buffer is taken by the same index that takes the stream.
  const picks = new Set([...streams].map(name => name.match(/\[(\w+)\]$/)?.[1]).filter(Boolean));
  const into = what(code.slice(read).match(/^readinto\(\s*(\w+(?:\[\w+\])?)/)?.[1] ?? '');
  const own = !picks.size || picks.has(into.match(/\[(\w+)\]$/)?.[1]);
  return own ? '' : 'Each stream needs a buffer of its own. Read file k into <code>h[j]</code>, taken with the same <code>j</code> as its stream, not into one buffer that a copy in the other stream may still be reading.';
};
const timeline = (most, refuse, hints) => ({cards: [{picture: 'rows'}, {picture: 'waited'}], most, refuse, hints});

export default {
  id: 'feed-from-disk',
  part: 2,
  pictures: false,
  title: 'Feed the GPU from a disk',
  objective: 'Bring four files from a disk to the GPU in four steps, and shorten the run in the model at each one.',
  intro: `<p>Four files on the simulated disk hold 128 KB each. Every number of file k is k. The program reads each file, copies it to the GPU, doubles it with the kernel <code>scale</code>, and prints the first number of each file: 0, 2, 4 and 6.</p>
<p>The program is right from the start, but slow. In this project you shorten it in four steps. Each step begins with your program from the step before. Below Output, the timeline shows where the time goes, and the goal of each step is a time.</p>
<p>The project is optional. It uses what the chapters “Where does the time go?”, “Copy while the GPU works” and “From a disk” showed. All times are times in the model, from its declared numbers. They are not times of a real machine.</p>`,
  finished: {
    text: 'Your program reads the four files straight into the GPU, and the GPU works on one file while the disk reads the next. The run went from 1,304 µs to 505 µs in the model. The disk is now the slowest row, and most of its time is the fixed cost of each read.',
  },
  steps: [{
    id: 'one-copy',
    title: 'One copy for each file',
    goal: '<p>The program copies each file to the GPU in 16 pieces, and each copy has a fixed cost. Look at the row “to the GPU” of the timeline first. Then copy each file in one copy. Make the run take less than 800 µs in the model, with the four files read whole and four launches of <code>scale</code>.</p>',
    help: ['How many copies to the GPU does the timeline show for one file?', 'Replace the loop over <code>p</code> with one line: <code>d.copy_to_device(x)</code>.'],
    outline: ['read the file with np.fromfile', 'copy it to d in one copy', 'start scale on d', 'copy the first number back into r[k]'],
    program: GIVEN,
    wanted: WANTED,
    explain,
    again,
    timeline: timeline(800, (source, reply) => FILES(source, reply) || keep({inBytes: {min: 4 * 4 * (1 << 15)}})(source, reply),
      ['The row “to the GPU” still has many short bars for each file.', 'One copy for each file: <code>d.copy_to_device(x)</code> in place of the loop over <code>p</code>.']),
    answer: ONE_COPY,
    why: 'Each copy pays its fixed cost once, so 4 copies cost less than 64.',
    pass: 'The run takes 704 µs in the model, where it took 1,304 µs. 60 fixed costs of copies are gone.',
  }, {
    id: 'pinned',
    title: 'Pinned buffers',
    goal: '<p>Each file comes into a NumPy array, which is pageable, so each copy first goes through the driver’s own buffer. Read each file into a pinned buffer <code>h</code> instead, made once with <code>cuda.pinned_array(n, t)</code>, and make <code>r</code> pinned too. To read a file into an array that exists, open it with <code>open(name, \'rb\')</code> and call <code>f.readinto(h)</code>. Make the run take less than 690 µs in the model.</p>',
    help: ['Which arrays does a copy to or from the GPU use? Both should be pinned.', '<code>h = cuda.pinned_array(n, t)</code> and <code>r = cuda.pinned_array(4, t)</code> before the loop. In the loop: <code>with open(name, \'rb\') as f:</code> and <code>f.readinto(h)</code>, then <code>d.copy_to_device(h)</code>.'],
    outline: ['make h and r with cuda.pinned_array', 'in the loop, read the file into h with readinto', 'copy h to d'],
    wanted: WANTED,
    explain,
    again,
    timeline: timeline(690, (source, reply) => readsInto(source) || pinned(reply) || FILES(source, reply),
      ['A copy still goes through the driver’s buffer: look for bars in the CPU’s row beside each copy.', 'Make <code>h</code> and <code>r</code> with <code>cuda.pinned_array</code>, and read each file into <code>h</code> with <code>f.readinto(h)</code>.']),
    answer: PINNED,
    why: 'A copy from pinned memory skips the copy into the driver’s buffer.',
    pass: 'The run takes 678 µs in the model, only 26 µs less. Pinned memory matters for what it allows: a copy from it can run while the CPU goes on, which the next step uses.',
  }, {
    id: 'two-streams',
    title: 'Read while the GPU works',
    goal: '<p>The CPU waits for each file’s copies and kernel before it reads the next file. Give the work two streams, <code>ss</code>, each with its own buffer <code>h[j]</code> and GPU array <code>d[j]</code>, and let file k use stream <code>k % 2</code>. Pass <code>stream=s</code> to the copies and start the kernel as <code>scale[128, 256, s](g)</code>. Before the CPU reads a file into <code>h[j]</code>, wait for its stream with <code>s.synchronize()</code>: an earlier copy may still be reading that buffer. After the loop, <code>cuda.synchronize()</code> before the printing. Make the run take less than 600 µs in the model.</p>',
    help: ['While stream 0 copies and works on file 0, what can the CPU do with file 1?', 'Make <code>ss</code>, <code>d</code> and <code>h</code> as lists of two. In the loop: <code>j = k % 2</code>, <code>s = ss[j]</code>, <code>s.synchronize()</code>, the read into <code>h[j]</code>, then the copy, the kernel and the copy back, each in <code>s</code>.'],
    outline: ['two streams, two buffers h and two arrays d', 'file k uses stream k % 2', 'wait for the stream before the read into its buffer', 'copies and kernel in that stream', 'cuda.synchronize() after the loop'],
    wanted: WANTED,
    explain,
    again,
    timeline: timeline(600, (source, reply) => waits('readinto')(source) || pinned(reply) || FILES(source, reply),
      ['The disk row and the SMs’ row still take turns. Look at what the CPU does while the GPU works.', 'Two streams, with <code>stream=s</code> on the copies and <code>scale[128, 256, s]</code>, and nothing that makes the CPU wait in the loop but <code>s.synchronize()</code>.']),
    answer: STREAMS,
    why: 'The GPU works on one file while the disk reads the next.',
    pass: 'The run takes 545 µs in the model. The copies and the kernels now run beside the reads.',
  }, {
    id: 'direct',
    title: 'The direct path',
    goal: '<p>Each file still stops in the CPU’s memory on its way to the GPU. Turn on the model’s direct path, <code>model.direct_path = True</code>, and read each file straight into its GPU array with <code>read_into_gpu(name, g)</code>. Import both from <code>course</code>, as in the chapter “From a disk”. The buffers <code>h</code> and the copies to the GPU are then not needed. Make the run take less than 520 µs in the model.</p>',
    help: ['A read into the GPU is in no stream. What must it wait for before it writes into <code>d[j]</code>?', 'Add <code>from course import model</code> and <code>from course import read_into_gpu</code>, set <code>model.direct_path = True</code>, and in the loop, after <code>s.synchronize()</code>: <code>g = d[j]</code>, <code>read_into_gpu(name, g)</code>, then the kernel and the copy back in <code>s</code>.'],
    outline: ['import model and read_into_gpu from course', 'model.direct_path = True', 'wait for the stream, then read the file into d[j]', 'kernel and copy back in that stream'],
    wanted: WANTED,
    explain,
    again,
    timeline: timeline(520, (source, reply) => waits('read_into_gpu')(source) || FILES(source, reply),
      ['Each file still goes through the CPU’s memory: look at the CPU’s row beside each read.', 'Set <code>model.direct_path = True</code> and read each file with <code>read_into_gpu(name, g)</code>.']),
    answer: DIRECT,
    why: 'On the direct path the disk writes into the GPU’s memory, and the CPU copies nothing.',
    pass: 'The run takes 505 µs in the model. The disk is now the slowest row, and most of its time is the fixed cost of each of the four reads.',
  }],
};
