// SPDX-License-Identifier: MIT
// The project of part 6. A loader gets batches of samples ready on the CPU and runs a kernel on
// each, and each step shortens the run in the modelled timeline: bigger batches, the total kept on
// the GPU, pinned buffers, and two streams. The times are the model's, from its declared numbers,
// measured with runtime-gpu v0.1.0-rc.7, never those of a real GPU.
import {keep} from '../timeline.mjs';

const HEAD = `from numba import cuda
import numpy as np
from course import model

@cuda.jit
def score(a, n, o):
    i = cuda.grid(1)
    s = 0.0
    for j in range(i, n, 1024):
        s += a[j]
    cuda.atomic.add(o, 0, s)

N = 250000
t = np.float32
x = np.arange(N, dtype=t) % 8
`;
const GIVEN = `${HEAD}
B = 1 << 14
total = 0.0
for k in range(0, N, B):
    b = x[k:k + B]
    model.prepare(b)
    d = cuda.to_device(b)
    o = cuda.to_device(
        np.zeros(1, t))
    score[4, 256](d, b.size, o)
    total += o.copy_to_host()[0]
print(int(total))
`;
const BIG = GIVEN.replace('B = 1 << 14', 'B = 1 << 16');
const ON_GPU = `${HEAD}
B = 1 << 16
o = cuda.to_device(np.zeros(1, t))
for k in range(0, N, B):
    b = x[k:k + B]
    model.prepare(b)
    d = cuda.to_device(b)
    score[4, 256](d, b.size, o)
print(int(o.copy_to_host()[0]))
`;
const PINNED = `${HEAD}
B = 1 << 16
o = cuda.to_device(np.zeros(1, t))
h = cuda.pinned_array(B, t)
d = cuda.device_array(B, t)
for k in range(0, N, B):
    c = min(B, N - k)
    h[:c] = x[k:k + c]
    model.prepare(h[:c])
    d[:c].copy_to_device(h[:c])
    score[4, 256](d, c, o)
print(int(o.copy_to_host()[0]))
`;
const STREAMS = `${HEAD}
B = 1 << 16
o = cuda.to_device(np.zeros(1, t))
two = range(2)
ss = [cuda.stream() for j in two]
h = [cuda.pinned_array(B, t)
     for j in two]
d = [cuda.device_array(B, t)
     for j in two]
for k in range(0, N, B):
    c = min(B, N - k)
    j = (k // B) % 2
    s = ss[j]
    s.synchronize()
    h[j][:c] = x[k:k + c]
    model.prepare(h[j][:c])
    d[j][:c].copy_to_device(
        h[j][:c], stream=s)
    score[4, 256, s](d[j], c, o)
cuda.synchronize()
print(int(o.copy_to_host()[0]))
`;
export const PROGRAMS = {GIVEN, BIG, ON_GPU, PINNED, STREAMS};

const WANTED = [875000];
const again = {find: /% 8/, put: '% 4', wanted: [375000],
  words: 'Output shows the wanted sum for these samples, but not for others. The page made the samples 0 to 3 in place of 0 to 7, and Output was wrong.'};
function explain(got) {
  if (got.length !== 1) return 'The page looks for one whole number in Output, the sum of all samples. Leave the printing at the end as it is.';
  if (got[0] > 875000) return `Output shows ${got[0]}, more than the sum of the samples. Is a sample counted twice? The last batch is shorter than <code>B</code>: count only its own samples.`;
  return `Output shows ${got[0]}, less than 875000, the sum of the samples. Does every batch go through <code>score</code>, the short last one too, and does every sum land in <code>o</code>?`;
}
// What every step keeps: 4 batches, each got ready by the CPU and run by score, and every sample copied to the GPU.
const BYTES = 4 * 250000, BATCHES = keep({kernel: 4, cpu: 4, cpuBytes: {min: BYTES}, inBytes: {min: BYTES}});
// From step 2 on, the total comes back once, at the end.
const ONCE = keep({out: 1});
// Pinned memory, read from the run: every copy of a batch to the GPU is from pinned memory. The total,
// a few bytes, may come from and go back to a NumPy array.
const pinned = reply => (reply?.timeline?.ops ?? []).some(op => op.kind === 'copy' && op.direction === 'in' && op.bytes >= 4096 && !op.pinned)
  ? 'A copy to the GPU still comes from pageable memory. Make the buffer <code>h</code> with <code>cuda.pinned_array</code>, put each batch into it, and copy from it to the GPU.' : '';
// The runtime finds no missing wait when the CPU writes into pinned memory with NumPy while a copy may
// still read it. So the page looks at a loop that writes into a pinned buffer: it must wait for a stream
// before its first write. It stays silent when it finds no such loop.
const indent = line => line.length - line.trimStart().length;
export function waitsBeforeWrite(source) {
  const text = source.replace(/#.*$/gm, ''), lines = text.split('\n');
  // The buffers: names given cuda.pinned_array, alone or in a list. h when none is found.
  const names = [...text.matchAll(/^\s*(\w+)\s*=\s*\[?\s*cuda\.pinned_array\(/gm)].map(([, name]) => name), any = (names.length ? names : ['h']).join('|');
  const WRITE = new RegExp(`^\\s+((${any})\\b[^=]*\\]\\s*=(?!=)|.*copyto\\(\\s*(${any})\\b)`);
  for (const [i, line] of lines.entries()) {
    if (!/^\s*(for|while)\b.*:\s*$/.test(line)) continue;
    const body = [];
    for (const inner of lines.slice(i + 1)) { if (inner.trim() && indent(inner) <= indent(line)) break; body.push(inner); }
    const write = body.findIndex(inner => WRITE.test(inner));
    // A loop that only fills the buffers, with no copy or launch, needs no wait.
    const works = body.some(inner => /copy_to_device\(|^\s*\w+\[[^\]]+\]\(/.test(inner));
    if (works && write >= 0 && !body.slice(0, write).some(inner => /\.synchronize\(\)/.test(inner)))
      return 'Before the CPU writes the next batch into <code>h[j]</code>, wait for its stream with <code>s.synchronize()</code>: a copy from that buffer may still be running. The runtime does not report this missing wait, so the page looks for it.';
  }
  return '';
}
const timeline = (most, refuse, hints) => ({cards: [{picture: 'rows'}, {picture: 'engines'}], most, refuse, hints});

export default {
  id: 'batch-loader',
  part: 5,
  pictures: false,
  title: 'A loader for a model',
  objective: 'Feed a neural network batch after batch in four steps, and shorten the run in the model at each one.',
  intro: `<p>A loader gets the data of a neural network ready one batch at a time. Here 250,000 samples wait in the CPU’s memory, each a number from 0 to 7. For each batch the CPU gets it ready, a copy takes it to the GPU, and the kernel <code>score</code> adds its samples to a total. Output shows the sum of all samples, 875000.</p>
<p><code>model.prepare(b)</code> stands for the CPU’s work on a batch, such as unpacking it. In the model it takes 200 µs for each MB, and changes nothing. <code>score</code> starts 1,024 threads, and each adds every 1,024th sample of the batch, from its own number on.</p>
<p>The program is right from the start, but slow. In this project you shorten it in four steps. Each step begins with your program from the step before. Below Output, the timeline shows where the time goes, and a second picture shows how busy each part of the machine was. The goal of each step is a time.</p>
<p>The project is optional. It uses what the chapters “Copy while the GPU works”, “Profiling a whole program” and “Batches” showed. All times are times in the model, from its declared numbers. They are not times of a real machine.</p>`,
  finished: {
    text: 'Your loader gets the next batch ready while the GPU copies and works on the one before. The run went from 1,072 µs to 248 µs in the model. The CPU is now the busiest part: it works for 191 µs of the 248. Only less work on the CPU for each batch would make the run much shorter now.',
  },
  steps: [{
    id: 'bigger-batches',
    title: 'Bigger batches',
    goal: '<p>Each batch pays fixed costs: two copies to the GPU, a launch, and a copy back. With 16,384 samples in a batch, the program has 16 batches. Look at the timeline first. Then make each batch 65,536 samples, <code>B = 1 &lt;&lt; 16</code>, so that 4 batches remain. The last one is shorter: keep counting only its own samples. Make the run take less than 600 µs in the model.</p>',
    help: ['How many short bars does each row of the timeline show, and what does each of them cost?', 'Change one line: <code>B = 1 &lt;&lt; 16</code>. The slice and <code>b.size</code> already handle the shorter last batch.'],
    outline: ['make B 65,536 samples, so 4 batches', 'each batch: get it ready, copy it, score it', 'the last batch is shorter than B'],
    program: GIVEN,
    wanted: WANTED,
    explain,
    again,
    timeline: timeline(600, BATCHES, ['The rows still show many short bars: each one pays a fixed cost.', 'Make the batches bigger: <code>B = 1 &lt;&lt; 16</code> gives 4 batches.']),
    answer: BIG,
    why: 'Each batch pays its fixed costs once, so 4 batches cost less than 16.',
    pass: 'The run takes 472 µs in the model, where it took 1,072 µs. The fixed costs of copies and launches are paid 4 times, not 16.',
  }, {
    id: 'total-on-the-gpu',
    title: 'Keep the total on the GPU',
    goal: '<p>For each batch the program copies a zero to the GPU for <code>o</code>, and copies the batch’s sum back. The CPU waits for each sum before it gets the next batch ready. Make <code>o</code> once, before the loop, so that <code>score</code> adds every batch to the same total on the GPU. Copy it back once, after the loop, and print it. Make the run take less than 400 µs in the model.</p>',
    help: ['What does the CPU do with the sum of each batch, other than add it up? Could the GPU add it up?', 'Make <code>o = cuda.to_device(np.zeros(1, t))</code> before the loop, take the two lines of <code>o</code> and <code>total</code> out of the loop, and after it print <code>int(o.copy_to_host()[0])</code>.'],
    outline: ['make o once, before the loop', 'score adds every batch into o', 'copy o back once, after the loop'],
    wanted: WANTED,
    explain,
    again,
    timeline: timeline(400, (source, reply) => BATCHES(source, reply) || ONCE(source, reply),
      ['The row “back” still has a bar for each batch.', 'One total on the GPU: make <code>o</code> before the loop, and copy it back once after it.']),
    answer: ON_GPU,
    why: 'The GPU adds up the batches, so the CPU no longer waits for each sum.',
    pass: 'The run takes 352 µs in the model. Three copies of a sum back, three copies of a zero in, and the CPU’s wait for each sum are gone.',
  }, {
    id: 'pinned-buffer',
    title: 'One pinned buffer',
    goal: '<p>Each batch is a slice of a NumPy array, which is pageable, so each copy first goes through the driver’s own buffer, on the CPU. Make a pinned buffer <code>h</code> of <code>B</code> samples and a GPU array <code>d</code> of <code>B</code> samples, once, before the loop. In the loop, with <code>c = min(B, N - k)</code> samples in the batch, put the batch into <code>h[:c]</code>, get it ready there, copy <code>h[:c]</code> to <code>d[:c]</code>, and pass <code>c</code> to <code>score</code>. Make the run take less than 330 µs in the model.</p>',
    help: ['Which part of the CPU’s row is not <code>model.prepare</code>? Look beside each copy to the GPU.', 'Before the loop: <code>h = cuda.pinned_array(B, t)</code> and <code>d = cuda.device_array(B, t)</code>. In the loop: <code>c = min(B, N - k)</code>, <code>h[:c] = x[k:k + c]</code>, <code>model.prepare(h[:c])</code>, <code>d[:c].copy_to_device(h[:c])</code>, and <code>score[4, 256](d, c, o)</code>.'],
    outline: ['make h pinned and d on the GPU, once', 'c samples in this batch', 'put the batch into h[:c] and get it ready there', 'copy h[:c] to d[:c], and score c samples'],
    wanted: WANTED,
    explain,
    again,
    timeline: timeline(330, (source, reply) => pinned(reply) || BATCHES(source, reply) || ONCE(source, reply),
      ['The CPU’s row still has a short bar beside each copy to the GPU: the copy into the driver’s buffer.', 'Copy each batch into a pinned buffer <code>h</code>, and copy <code>h[:c]</code> to the GPU.']),
    answer: PINNED,
    why: 'A copy from pinned memory skips the copy into the driver’s buffer.',
    pass: 'The run takes 302 µs in the model. The CPU works 191 µs in place of 241, because it no longer copies each batch into the driver’s buffer.',
  }, {
    id: 'two-streams',
    title: 'Get the next batch ready while the GPU works',
    goal: '<p>The CPU still waits for each batch’s copy and kernel before it gets the next batch ready. Give the work two streams, <code>ss</code>, each with its own pinned buffer <code>h[j]</code> and GPU array <code>d[j]</code>, and let batch number <code>k // B</code> use stream <code>j = (k // B) % 2</code>. Pass <code>stream=s</code> to the copy and start the kernel as <code>score[4, 256, s]</code>. Before the CPU writes a batch into <code>h[j]</code>, wait for its stream with <code>s.synchronize()</code>: a copy from that buffer may still be running. After the loop, <code>cuda.synchronize()</code> before the copy of the total. Make the run take less than 280 µs in the model.</p>',
    help: ['While one stream copies and scores a batch, what can the CPU do with the next one?', 'Make <code>ss</code>, <code>h</code> and <code>d</code> as lists of two. In the loop: <code>j = (k // B) % 2</code>, <code>s = ss[j]</code>, <code>s.synchronize()</code>, then the batch into <code>h[j][:c]</code>, <code>model.prepare</code>, the copy with <code>stream=s</code> and <code>score[4, 256, s](d[j], c, o)</code>.'],
    outline: ['two streams, two pinned buffers h and two arrays d', 'batch k // B uses stream (k // B) % 2', 'wait for the stream before writing into its buffer', 'copy and kernel in that stream', 'cuda.synchronize() after the loop'],
    wanted: WANTED,
    explain,
    again,
    timeline: timeline(280, (source, reply) => waitsBeforeWrite(source) || pinned(reply) || BATCHES(source, reply) || ONCE(source, reply),
      ['The CPU’s row and the SMs’ row still take turns. Look at what the CPU does while the GPU works.', 'Two streams, with <code>stream=s</code> on the copy and <code>score[4, 256, s]</code>, and nothing that makes the CPU wait in the loop but <code>s.synchronize()</code>.']),
    answer: STREAMS,
    why: 'The CPU gets the next batch ready while the GPU copies and scores the one before.',
    pass: 'The run takes 248 µs in the model. The CPU is now the busiest part, at 77% of the run.',
  }],
};
