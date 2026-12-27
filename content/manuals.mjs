// SPDX-License-Identifier: MIT
// The Manuals panel: every call of Numba and NumPy that the lessons use, in our own words, with a link to its page in
// the official manual. `find` finds the call in a program. The lessons' programs decide in which
// lessons a call shows and where it is used first, so those lists cannot go out of date.
// `trial` is a whole program that holds the example, and `shows` is its output. The browser tests run it.
import {COURSE} from './course.mjs';

const NUMBA = 'https://numba.readthedocs.io/en/0.68.1/cuda-reference/', NUMPY = 'https://numpy.org/doc/2.0/reference/';
const START = 'from numba import cuda\nimport numpy as np\n\n';
const STORE = START + '@cuda.jit\ndef store(out):\n    i = cuda.grid(1)\n    if i < out.size:\n        out[i] = 10 * i\n\n';
const SWAP = START + '@cuda.jit\ndef swap(out):\n    s = cuda.shared.array(4, np.int32)\n    t = cuda.threadIdx.x\n    s[t] = 10 * t\n    cuda.syncthreads()\n    out[t] = s[3 - t]\n\nout = cuda.to_device(np.zeros(4, np.int32))\nswap[1, 4](out)\nprint(out.copy_to_host())';
const TWO = 'Use two GPUs', PAIR = START + 'cuda.select_device(0)\na = cuda.to_device(np.array([1, 2, 3]))\ng0 = cuda.current_context()\ncuda.select_device(1)\ng1 = cuda.current_context()\n';
const KERNEL = 'Write and start a kernel', MOVE = 'Move data between CPU and GPU', ARRAY = 'Make and read arrays', SHARE = 'Share a place between threads';
export const CALLS = [
  {id: 'jit', group: KERNEL, name: '@cuda.jit', find: /@cuda\.jit\b/, what: 'Makes the function below it a kernel, a function for the GPU.', example: '@cuda.jit\ndef store(out):\n    out[0] = 42', note: 'A kernel returns nothing. It stores its results in an array.',
    manual: 'Numba', docs: NUMBA + 'kernel.html#numba.cuda.jit', words: 'decorator compile translate', trial: START + '@cuda.jit\ndef store(out):\n    out[0] = 42\n\nout = cuda.to_device(np.zeros(4, np.int32))\nstore[1, 1](out)\nprint(out.copy_to_host())', shows: '[42  0  0  0]'},
  {id: 'launch', group: KERNEL, name: 'kernel[blocks, threads](…)', find: /^\w+\[\w+, \w+\]\(/m, what: 'Starts the kernel. The two numbers are the blocks, and the threads in each block.', example: 'store[2, 4](out)', note: 'This line starts 2 × 4 = 8 threads.',
    manual: 'Numba', docs: NUMBA + 'kernel.html#dispatcher-objects', words: 'launch run call', trial: STORE + 'out = cuda.to_device(np.zeros(8, np.int32))\nstore[2, 4](out)\nprint(out.copy_to_host())', shows: '[ 0 10 20 30 40 50 60 70]'},
  {id: 'grid', group: KERNEL, name: 'cuda.grid(1)', find: /cuda\.grid\(1\)/, what: 'Gives a thread its own number. The first thread gets 0.', example: 'i = cuda.grid(1)\nout[i] = 10 * i', note: 'The numbers go on from block to block. With [2, 4] they are 0 to 7.',
    manual: 'Numba', docs: NUMBA + 'kernel.html#numba.cuda.grid', words: 'index', trial: START + '@cuda.jit\ndef store(out):\n    i = cuda.grid(1)\n    out[i] = 10 * i\n\nout = cuda.to_device(np.zeros(8, np.int32))\nstore[2, 4](out)\nprint(out.copy_to_host())', shows: '[ 0 10 20 30 40 50 60 70]'},
  {id: 'laneid', group: KERNEL, name: 'cuda.laneid', find: /cuda\.laneid/, what: 'Gives the place of a thread in its warp, from 0 to 31.', example: 'lane[i] = cuda.laneid', note: 'The places start again at 0 in every warp, and in every block.',
    manual: 'Numba', docs: NUMBA + 'kernel.html#numba.cuda.laneid', words: 'index', trial: START + '@cuda.jit\ndef place(lane):\n    i = cuda.grid(1)\n    lane[i] = cuda.laneid\n\nlane = cuda.to_device(np.zeros(40, np.int32))\nplace[1, 40](lane)\nprint(lane.copy_to_host()[28:])', shows: '[28 29 30 31  0  1  2  3  4  5  6  7]'},
  {id: 'to-device', group: MOVE, name: 'cuda.to_device(array)', find: /cuda\.to_device\(/, what: 'Copies an array to the GPU’s memory and gives you the GPU’s array.', example: 'out = cuda.to_device(values)', note: 'The array in the CPU’s memory stays as it is.',
    manual: 'Numba', docs: NUMBA + 'memory.html#numba.cuda.to_device', words: 'send upload', trial: STORE + 'values = np.zeros(4, np.int32)\nout = cuda.to_device(values)\nstore[1, 4](out)\nprint(values)', shows: '[0 0 0 0]'},
  {id: 'to-host', group: MOVE, name: 'array.copy_to_host()', find: /\.copy_to_host\(\)/, what: 'Copies a GPU array back to the CPU’s memory, as a NumPy array.', example: 'print(out.copy_to_host())', note: 'Copy the result back before you print it.',
    manual: 'Numba', docs: NUMBA + 'memory.html#numba.cuda.cudadrv.devicearray.DeviceNDArray.copy_to_host', words: 'result download', trial: STORE + 'out = cuda.to_device(np.zeros(4, np.int32))\nstore[1, 4](out)\nprint(out.copy_to_host())', shows: '[ 0 10 20 30]'},
  {id: 'array-like', group: MOVE, name: 'cuda.device_array_like(array)', find: /cuda\.device_array_like\(/, what: 'Makes a GPU array with the same length and type, without copying the values.', example: 'out = cuda.device_array_like(a)', note: 'The places are not set to 0. Store a value in each place before you read it.',
    manual: 'Numba', docs: NUMBA + 'memory.html#numba.cuda.device_array_like', words: 'empty new', trial: STORE + 'a = np.zeros(4, np.int32)\nout = cuda.device_array_like(a)\nstore[1, 4](out)\nprint(out.copy_to_host())', shows: '[ 0 10 20 30]'},
  {id: 'atomic-add', group: SHARE, name: 'cuda.atomic.add(array, place, number)', find: /cuda\.atomic\.add\(/, what: 'Adds a number to one place of an array. No other thread can change that place in between.', example: 'cuda.atomic.add(counts, 0, 1)', note: 'Use it when several threads add to the same place.',
    manual: 'Numba', docs: NUMBA + 'kernel.html#numba.cuda.atomic.add', words: 'count sum race together', trial: START + '@cuda.jit\ndef count(counts):\n    cuda.atomic.add(counts, 0, 1)\n\ncounts = cuda.to_device(np.zeros(1, np.int32))\ncount[2, 4](counts)\nprint(counts.copy_to_host())', shows: '[8]'},
  {id: 'syncthreads', group: SHARE, name: 'cuda.syncthreads()', find: /cuda\.syncthreads\(\)/, what: 'A barrier. Each thread waits here until all threads of its block have come to this line.', example: 's[t] = 10 * t\ncuda.syncthreads()\nout[t] = s[3 - t]', note: 'Every thread of the block must come to it. Do not put it inside an if.',
    manual: 'Numba', docs: NUMBA + 'kernel.html#numba.cuda.syncthreads', words: 'barrier wait synchronize', trial: SWAP, shows: '[30 20 10  0]'},
  {id: 'shared-array', group: SHARE, name: 'cuda.shared.array(length, type)', find: /cuda\.shared\.array\(/, what: 'Makes an array in shared memory. Each block has its own.', example: 's = cuda.shared.array(4, np.int32)', note: 'Its places are not set to 0. Store a value in each place before you read it.',
    manual: 'Numba', docs: NUMBA + 'kernel.html#numba.cuda.shared.array', words: 'block small fast', trial: SWAP, shows: '[30 20 10  0]'},
  {id: 'thread-index', group: KERNEL, name: 'cuda.threadIdx.x', find: /cuda\.threadIdx\.x/, what: 'The number of the thread inside its own block.', example: 't = cuda.threadIdx.x', note: 'It starts at 0 in every block.',
    manual: 'Numba', docs: NUMBA + 'kernel.html#numba.cuda.threadIdx', words: 'index', trial: START + '@cuda.jit\ndef store(out):\n    i = cuda.grid(1)\n    t = cuda.threadIdx.x\n    out[i] = t\n\nout = cuda.to_device(np.zeros(8, np.int32))\nstore[2, 4](out)\nprint(out.copy_to_host())', shows: '[0 1 2 3 0 1 2 3]'},
  {id: 'shuffle-down', group: SHARE, name: 'cuda.shfl_down_sync(mask, value, step)', find: /cuda\.shfl_down_sync\(/, what: 'Gives each thread of a warp the value of the thread step places further on in the same warp.', example: 'w = cuda.shfl_down_sync(0xffffffff, v, 1)', note: 'The mask 0xffffffff says that all 32 threads of the warp take part. A thread near the end of the warp gets its own value back.',
    manual: 'Numba', docs: NUMBA + 'intrinsics.html#warp-intrinsics', words: 'warp pass exchange shuffle', trial: START + '@cuda.jit\ndef next_one(a, out):\n    t = cuda.threadIdx.x\n    v = a[t]\n    w = cuda.shfl_down_sync(0xffffffff, v, 1)\n    out[t] = w\n\na = cuda.to_device(np.arange(32, dtype=np.int32))\nout = cuda.device_array_like(a)\nnext_one[1, 32](a, out)\nprint(out.copy_to_host()[28:])', shows: '[29 30 31 31]'},
  {id: 'thread-index-y', group: KERNEL, name: 'cuda.threadIdx.y', find: /cuda\.threadIdx\.y/, what: 'The second number of the thread inside its block, when the block has two numbers for its size.', example: 'y = cuda.threadIdx.y', note: 'A launch such as [1, (4, 2)] gives blocks of 4 × 2 threads. The threads are numbered x first, then y, and each 32 in turn make one warp. When the width is a multiple of 32, each warp holds one y.',
    manual: 'Numba', docs: NUMBA + 'kernel.html#numba.cuda.threadIdx', words: 'index two 2D rows', trial: START + '@cuda.jit\ndef store(out):\n    x = cuda.threadIdx.x\n    y = cuda.threadIdx.y\n    out[y, x] = 10 * y + x\n\nout = cuda.to_device(np.zeros((2, 4), np.int32))\nstore[1, (4, 2)](out)\nprint(out.copy_to_host())', shows: '[[ 0  1  2  3]\n [10 11 12 13]]'},
  {id: 'block-index', group: KERNEL, name: 'cuda.blockIdx.x', find: /cuda\.blockIdx\.x/, what: 'The number of the block that the thread belongs to.', example: 'b = cuda.blockIdx.x', note: 'All threads of a block have the same number here.',
    manual: 'Numba', docs: NUMBA + 'kernel.html#numba.cuda.blockIdx', words: 'index', trial: START + '@cuda.jit\ndef store(out):\n    i = cuda.grid(1)\n    b = cuda.blockIdx.x\n    out[i] = b\n\nout = cuda.to_device(np.zeros(8, np.int32))\nstore[2, 4](out)\nprint(out.copy_to_host())', shows: '[0 0 0 0 1 1 1 1]'},
  {id: 'np-ones', group: ARRAY, name: 'np.ones(length, type)', find: /np\.ones\(/, what: 'Makes an array filled with ones.', example: 'a = np.ones(4, np.int64) * 5', note: 'With * 5 behind it, every place holds 5.',
    manual: 'NumPy', docs: NUMPY + 'generated/numpy.ones.html', trial: START + 'a = np.ones(4, np.int64) * 5\nprint(a)', shows: '[5 5 5 5]'},
  {id: 'np-array', group: ARRAY, name: 'np.array(list)', find: /np\.array\(/, what: 'Makes an array from the values in a list.', example: 'a = np.array([4, 5, 6])',
    manual: 'NumPy', docs: NUMPY + 'generated/numpy.array.html', trial: START + 'a = np.array([4, 5, 6])\nprint(a)', shows: '[4 5 6]'},
  {id: 'np-zeros', group: ARRAY, name: 'np.zeros(length, type)', find: /np\.zeros\(/, what: 'Makes an array filled with zeros.', example: 'values = np.zeros(4, np.int32)', note: 'This array has four places. Each one holds 0.',
    manual: 'NumPy', docs: NUMPY + 'generated/numpy.zeros.html', words: 'empty new', trial: START + 'values = np.zeros(4, np.int32)\nprint(values)', shows: '[0 0 0 0]'},
  {id: 'np-full', group: ARRAY, name: 'np.full(length, value)', find: /np\.full\(/, what: 'Makes an array with the same value in every place.', example: 'marks = np.full(4, -1)', note: 'Add a type for other numbers: np.full(4, -1, np.float32).',
    manual: 'NumPy', docs: NUMPY + 'generated/numpy.full.html', words: 'fill mark constant', trial: START + 'marks = np.full(4, -1)\nprint(marks)', shows: '[-1 -1 -1 -1]'},
  {id: 'np-int32', group: ARRAY, name: 'np.int32', find: /np\.int32/, what: 'The type of a whole number that is stored in 32 bits.', example: 'values = np.zeros(4, np.int32)',
    manual: 'NumPy', docs: NUMPY + 'arrays.scalars.html#numpy.int32', words: 'integer dtype', trial: START + 'values = np.zeros(4, np.int32)\nprint(values.dtype)', shows: 'int32'},
  {id: 'np-int8', group: ARRAY, name: 'np.int8', find: /np\.int8\b/, what: 'The type of a whole number that is stored in 8 bits, one byte. It holds the numbers from -128 to 127.', example: 'q = np.zeros(4, np.int8)',
    manual: 'NumPy', docs: NUMPY + 'arrays.scalars.html#numpy.int8', words: 'integer dtype byte small', trial: START + 'q = np.zeros(4, np.int8)\nprint(q.dtype)', shows: 'int8'},
  {id: 'np-int64', group: ARRAY, name: 'np.int64', find: /np\.int64/, what: 'The type of a whole number that is stored in 64 bits. Whole numbers in a list become this type.', example: 'sums = np.zeros(2, np.int64)',
    manual: 'NumPy', docs: NUMPY + 'arrays.scalars.html#numpy.int64', words: 'integer dtype', trial: START + 'sums = np.zeros(2, np.int64)\nprint(sums.dtype)', shows: 'int64'},
  {id: 'atomic-max', group: SHARE, name: 'cuda.atomic.max(array, place, number)', find: /cuda\.atomic\.max\(/, what: 'Keeps the larger of a number and one place of an array in that place. No other thread can change that place in between.', example: 'cuda.atomic.max(big, 0, s[i])', note: 'Use it when several threads look for the largest number.',
    manual: 'Numba', docs: NUMBA + 'kernel.html#numba.cuda.atomic.max', words: 'largest maximum biggest together', trial: START + '@cuda.jit\ndef top(s, big):\n    i = cuda.grid(1)\n    cuda.atomic.max(big, 0, s[i])\n\ns = np.array([3, 9, 4, 7])\nbig = cuda.to_device(np.zeros(1, np.int64))\ntop[1, 4](cuda.to_device(s), big)\nprint(big.copy_to_host())', shows: '[9]'},
  {id: 'math-exp', group: KERNEL, name: 'math.exp(x)', find: /math\.exp\(/, what: 'Gives the number e, about 2.72, to the power x. The result is above 0 for every x, and grows fast when x grows.', example: 'e = math.exp(2)', note: 'Write import math at the top of the program. A kernel can use it too.',
    manual: 'Python', docs: 'https://docs.python.org/3.12/library/math.html#math.exp', words: 'exponential softmax power e', trial: 'import math\ne = math.exp(2)\nprint(round(e, 2))', shows: '7.39'},
  {id: 'np-float32', group: ARRAY, name: 'np.float32', find: /np\.float32/, what: 'The type of a number with a decimal point that is stored in 32 bits. It keeps about 7 digits.', example: 'total = np.float32(0)',
    manual: 'NumPy', docs: NUMPY + 'arrays.scalars.html#numpy.float32', words: 'decimal single precision dtype', trial: START + 'total = np.float32(0)\nprint(total + np.float32(0.5))', shows: '0.5'},
  {id: 'np-float64', group: ARRAY, name: 'np.float64', find: /np\.float64/, what: 'The type of a number with a decimal point that is stored in 64 bits. It keeps about 16 digits.', example: 'sums = np.zeros(2, np.float64)', note: 'It takes twice as much memory as np.float32.',
    manual: 'NumPy', docs: NUMPY + 'arrays.scalars.html#numpy.float64', words: 'decimal double precision dtype', trial: START + 'sums = np.zeros(2, np.float64)\nprint(sums.dtype)', shows: 'float64'},
  {id: 'size', group: ARRAY, name: 'array.size', find: /\.size\b/, what: 'The number of places in an array. It works in a kernel too.', example: 'if i < out.size:\n    out[i] = 10 * i', note: 'The places have the numbers 0 to size − 1.',
    manual: 'NumPy', docs: NUMPY + 'generated/numpy.ndarray.size.html', words: 'length', trial: STORE.replace('    if i < out.size:\n        out[i] = 10 * i', '    if i < out.size:\n        out[i] = 10 * i') + 'out = cuda.to_device(np.zeros(4, np.int32))\nstore[1, 6](out)\nprint(out.copy_to_host())', shows: '[ 0 10 20 30]'},
  {id: 'sum', group: ARRAY, name: 'array.sum()', find: /\.sum\(\)/, what: 'Adds up all values of an array on the CPU.', example: 'print(a.sum())', note: 'Copy a GPU array back to the CPU’s memory first.',
    manual: 'NumPy', docs: NUMPY + 'generated/numpy.ndarray.sum.html', words: 'total add', trial: START + 'a = np.array([4, 5, 6])\nprint(a.sum())', shows: '15'},
  {id: 'reshape', group: ARRAY, name: 'array.reshape(rows, columns)', find: /\.reshape\(/, what: 'Shows the same values as rows and columns.', example: 'rows = a.reshape(2, 3)', note: 'The number of values must stay the same: 2 × 3 = 6.',
    manual: 'NumPy', docs: NUMPY + 'generated/numpy.ndarray.reshape.html', words: 'table shape', trial: START + 'a = np.array([1, 2, 3, 4, 5, 6])\nrows = a.reshape(2, 3)\nprint(rows)', shows: '[[1 2 3]\n [4 5 6]]'},
  {id: 'np-isclose', group: ARRAY, name: 'np.isclose(array, array)', find: /np\.isclose\(/, what: 'Says for each pair of numbers whether the two are almost equal.', example: 'print(np.isclose(got, want))', note: 'The small difference that it allows is about 1 in 100000.',
    manual: 'NumPy', docs: NUMPY + 'generated/numpy.isclose.html', words: 'compare equal rounding test', trial: START + 'got = np.array([0.1, 0.2], np.float32)\nwant = np.array([0.1, 0.3])\nprint(np.isclose(got, want))', shows: '[ True False]'},
  {id: 'round', group: ARRAY, name: 'array.round(digits)', find: /\.round\(/, what: 'Rounds every number to this many digits after the decimal point.', example: 'print(a.round(1))', note: 'The array itself stays as it is.',
    manual: 'NumPy', docs: NUMPY + 'generated/numpy.ndarray.round.html', words: 'decimal', trial: START + 'a = np.array([3.937, 9.843])\nprint(a.round(1))', shows: '[3.9 9.8]'},
  {id: 'np-arange', group: ARRAY, name: 'np.arange(start, stop)', find: /np\.arange\(/, what: 'Makes an array of the whole numbers from start up to stop, without stop itself.', example: 'x = np.arange(1, 5)',
    manual: 'NumPy', docs: NUMPY + 'generated/numpy.arange.html', words: 'range numbers', trial: START + 'x = np.arange(1, 5)\nprint(x)', shows: '[1 2 3 4]'},
  {id: 'np-concatenate', group: ARRAY, name: 'np.concatenate((a, b))', find: /np\.concatenate\(/, what: 'Joins arrays into one: first the values of a, then those of b.', example: 'print(np.concatenate((y, z)))',
    manual: 'NumPy', docs: NUMPY + 'generated/numpy.concatenate.html', words: 'join append', trial: START + 'y = np.array([1, 2])\nz = np.array([7, 8])\nprint(np.concatenate((y, z)))', shows: '[1 2 7 8]'},
  {id: 'select-device', group: TWO, name: 'cuda.select_device(number)', find: /cuda\.select_device\(/, what: 'Selects a GPU by its number. The first GPU is 0.', example: 'cuda.select_device(1)', note: 'Later copies and kernels go to that GPU, until the program selects another one.',
    manual: 'Numba', docs: NUMBA + 'host.html#numba.cuda.select_device', words: 'device choose gpu', trial: START + 'cuda.select_device(1)\nb = cuda.to_device(np.array([5, 6]))\nprint(b.copy_to_host())', shows: '[5 6]'},
  {id: 'current-context', group: TWO, name: 'cuda.current_context()', find: /cuda\.current_context\(\)/, what: 'Gives the context of the selected GPU: its state, with its memory.', example: 'g0 = cuda.current_context()', note: 'Give the handle of the context to enable_peer_access.',
    manual: 'Numba', docs: NUMBA + 'host.html#numba.cuda.current_context', words: 'context state', trial: PAIR + 'print(g0 is g1)', shows: 'False'},
  {id: 'peer-access', group: TWO, name: 'context.enable_peer_access(handle)', find: /\.enable_peer_access\(/, what: 'Lets the selected GPU read the memory of the GPU that the handle names.', example: 'g1.enable_peer_access(g0.handle)', note: 'Call it with the GPU selected that gets the copy.',
    manual: 'Numba', docs: NUMBA + 'host.html#device-management', words: 'peer access copy between', trial: PAIR + 'g1.enable_peer_access(g0.handle)\nb = cuda.device_array_like(a)\nb.copy_to_device(a)\nprint(b.copy_to_host())', shows: '[1 2 3]'},
  {id: 'copy-to-device', group: TWO, name: 'array.copy_to_device(other)', find: /\.copy_to_device\(/, what: 'Copies the values of other into this GPU array. Other can be on the CPU or on a GPU.', example: 'b.copy_to_device(a)', note: 'From another GPU, the GPU of b needs peer access.',
    manual: 'Numba', docs: NUMBA + 'memory.html#numba.cuda.cudadrv.devicearray.DeviceNDArray.copy_to_device', words: 'copy peer move', trial: PAIR + 'g1.enable_peer_access(g0.handle)\nb = cuda.device_array_like(a)\nb.copy_to_device(a)\nprint(b.copy_to_host())', shows: '[1 2 3]'},
];
const units = COURSE.chapters.flatMap(({units}) => units);
// Not the solution: a list that has a call more than the page would give the answer away.
const programs = ({program = '', fix}) => `${program}\n${fix.program}`;
const usedIn = ({find}) => units.filter(unit => find.test(programs(unit)));
const place = unit => unit.isTask ? `the task of chapter ${unit.chapter.number}` : `lesson ${unit.number}`;
export const REFERENCE = {
  calls: CALLS.map(({find, trial, shows, ...call}) => ({...call, first: place(usedIn({find})[0])})),
  manuals: [
    {name: 'Numba', version: '0.68.1', docs: 'https://numba.readthedocs.io/en/0.68.1/cuda/index.html'},
    {name: 'NumPy', version: '2.0.2', docs: 'https://numpy.org/doc/2.0/'},
    {name: 'Python', version: '3.12', docs: 'https://docs.python.org/3.12/'},
  ],
  limits: {title: 'Calls that do not work here', items: ['The Numba manual also describes calls that this simulated GPU does not have. The course does not use them.', 'Examples are cuda.mapped_array and cuda.managed_array.']},
  // A project lists the calls of all its steps: its goals name them.
  lessons: Object.fromEntries([...units.map(unit => [unit.key, programs(unit)]), ...COURSE.projects.map(({key, steps}) => [key, steps.map(({program, answer}) => `${program}\n${answer}`).join('\n')])]
    .map(([key, text]) => [key, CALLS.filter(({find}) => find.test(text)).map(({id}) => id)])),
};
