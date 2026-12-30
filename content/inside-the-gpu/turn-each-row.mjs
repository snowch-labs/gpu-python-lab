// SPDX-License-Identifier: MIT
import {sharedFault} from '../shared-places.mjs';

const program = `from numba import cuda
import numpy as np

@cuda.jit
def turn(a, at, out):
    s = cuda.shared.array(
        4096, np.int64)
    t = cuda.threadIdx.x
    i = cuda.grid(1)
    s[t] = a[i]
    cuda.syncthreads()
    out[i] = s[at[t]]

a = cuda.to_device(np.arange(512))
at = 31 - np.arange(32)
at = cuda.to_device(at)
out = cuda.device_array_like(a)
turn[16, 32](a, at, out)
r = out.copy_to_host()
print(r[30:34], r[-2:])
`;
const wanted = [1, 0, 63, 62, 481, 480], places = [30, 31, 32, 33, 510, 511], same = (a, b) => String(a) === String(b);
export default {
  id: 'turn-each-row', kind: 'task', title: 'Two waits to find',
  objective: 'Find out from the cycles what a launch waits for, and take both waits away.',
  intro: `<p>The array <code>a</code> has 16 rows of 32 numbers. The kernel turns each row around, with one block for each row: the last number of a row comes first. Output shows the end of the first row, the start of the second, and the end of the last.</p>
<p>The threads of a block pass their numbers to each other in the array <code>s</code>. It stands in shared memory, a small memory that the threads of one block share.</p>
<p>The page runs the launch in the model GPU, a timing model of a small GPU. It has 2 SMs, the groups of cores that run the blocks. The model GPU counts the cycles, the ticks of the GPU’s clock.</p>`,
  program,
  fix: {
    goal: `<p>Output is right, but the launch takes about 2,300 cycles in this model GPU. Change the kernel so that it takes fewer than 1,100, with the same Output.</p>
<p>Run the program first. The two pictures below Output show what holds it back:</p>
<ul>
<li>when each of the 16 blocks runs. Do all of them have room at once?</li>
<li>what the first warp waits for. A warp is 32 threads that run together, here one block. Does it read something from memory that it could work out?</li>
</ul>`,
    program, wanted, shows: '[ 1  0 63 62] [481 480]',
    cycles: {
      most: 1100,
      refuse: source => sharedFault(source, 32),
      cards: [{picture: 'blocks', title: 'The blocks'}, {picture: 'share', title: 'The first warp'}],
      hints(launches) {
        if (launches.length > 1) return `The program has ${launches.length} launches. One launch can turn all rows.`;
        const [{blocks, blockCount, warps}] = launches, first = Math.min(...blocks.map(({end}) => end));
        if (blocks.some(({start}) => start > first)) return `Some of the ${blockCount} blocks wait until another one has ended. How many places of shared memory does a block ask for, and how many does it use?`;
        if (warps[0].memory > 800) return 'All blocks run at the same time now. But the first warp still waits for memory twice: for a number of <code>a</code>, and for a place from <code>at</code>. Can the thread work out the place from <code>t</code>?';
        return 'All blocks run at the same time. Look at the largest wait of the first warp.';
      },
    },
    again: {find: /np\.arange\(512\)/, put: 'np.arange(512) * 2', wanted: [2, 0, 126, 124, 962, 960], words: 'Output shows the wanted numbers, but not from the numbers in <code>a</code>. The page put other numbers there, and Output was wrong.'},
    // Says what is still wrong, from the numbers that the program printed.
    explain(got) {
      if (got.length !== 6) return 'The page looks for 6 numbers in Output. Leave the last two lines as they are.';
      if (same(got, places)) return 'Output shows the numbers in the order of <code>a</code>, so no row was turned around. Thread 0 of a block needs the last number of its row.';
      if (same(got, places.map(place => 511 - place))) return 'The program turned the whole array around. Each row should stay in its place, and only its own 32 numbers change their order.';
      const wrong = got.findIndex((value, i) => value !== wanted[i]);
      return `Place ${places[wrong]} of <code>out</code> holds ${got[wrong]}, and it should hold ${wanted[wrong]}. Each row should have its own 32 numbers, from the last to the first.`;
    },
    solution: [['        4096, np.int64)', '        32, np.int64)'], ['    out[i] = s[at[t]]', '    out[i] = s[31 - t]']],
    pass: 'All 16 blocks now run at the same time, and each warp waits for memory once. You found both waits from what the model GPU counted.',
  },
  done: 'This was the last page of the chapter “Inside the GPU”. You can see from the cycles what a launch waits for, and take the wait away.',
};
