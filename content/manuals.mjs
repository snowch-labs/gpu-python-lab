// SPDX-License-Identifier: MIT
// The Manuals panel: every call of Numba and NumPy that the lessons use, in our own words, with its page in the
// official manual. Where the course ships that page (manuals/, built with shared's platform/manuals), it opens
// whole in the panel, with its licence at the end; otherwise the entry links to it online. `find` finds the call in a program. The lessons' programs decide in which
// lessons a call shows and where it is used first, so those lists cannot go out of date.
// `trial` is a whole program that holds the example, and `shows` is its output. The browser tests run it.
import {COURSE} from './course.mjs';

const NUMBA = 'https://numba.readthedocs.io/en/0.68.1/cuda-reference/', NUMPY = 'https://numpy.org/doc/2.0/reference/';
const START = 'from numba import cuda\nimport numpy as np\n\n';
const STORE = START + '@cuda.jit\ndef store(out):\n    i = cuda.grid(1)\n    if i < out.size:\n        out[i] = 10 * i\n\n';
const SWAP = START + '@cuda.jit\ndef swap(out):\n    s = cuda.shared.array(4, np.int32)\n    t = cuda.threadIdx.x\n    s[t] = 10 * t\n    cuda.syncthreads()\n    out[t] = s[3 - t]\n\nout = cuda.to_device(np.zeros(4, np.int32))\nswap[1, 4](out)\nprint(out.copy_to_host())';
const TWO = 'Use two GPUs', PAIR = START + 'cuda.select_device(0)\na = cuda.to_device(np.array([1, 2, 3]))\ng0 = cuda.current_context()\ncuda.select_device(1)\ng1 = cuda.current_context()\n';
const KERNEL = 'Write and start a kernel', MOVE = 'Move data between CPU and GPU', ARRAY = 'Make and read arrays', SHARE = 'Share a place between threads';
const TIME = 'Time the work and overlap it', DISK = 'Read files';
// The runtime's own calls: the settings of its modelled timeline, and its read from the simulated disk.
const RUNTIME = 'https://github.com/snowch-labs/runtime-gpu/blob/runtime-gpu-v0.1.0-rc.7/runtime/js/INTERFACE.md';
const TIMED = START + 'a = cuda.event()\nb = cuda.event()\na.record()\nb.record()\nb.synchronize()\n';
const FILE = START + "np.arange(4, dtype=np.float32).tofile('/disk/a.bin')\n";
export const CALLS = [
  {id: 'jit', inHelp: 'cuda.jit', group: KERNEL, name: '@cuda.jit', find: /@cuda\.jit\b/, what: 'Makes the function below it a kernel, a function for the GPU.', example: '@cuda.jit\ndef store(out):\n    out[0] = 42', note: 'A kernel returns nothing. It stores its results in an array.',
    manual: 'Numba', docs: NUMBA + 'kernel.html#numba.cuda.jit', words: 'decorator compile translate', trial: START + '@cuda.jit\ndef store(out):\n    out[0] = 42\n\nout = cuda.to_device(np.zeros(4, np.int32))\nstore[1, 1](out)\nprint(out.copy_to_host())', shows: '[42  0  0  0]'},
  {id: 'launch', group: KERNEL, name: 'kernel[blocks, threads](…)', find: /^\w+\[\w+, \w+\]\(/m, what: 'Starts the kernel. The two numbers are the blocks, and the threads in each block.', example: 'store[2, 4](out)', note: 'This line starts 2 × 4 = 8 threads.',
    manual: 'Numba', docs: NUMBA + 'kernel.html#dispatcher-objects', words: 'launch run call', trial: STORE + 'out = cuda.to_device(np.zeros(8, np.int32))\nstore[2, 4](out)\nprint(out.copy_to_host())', shows: '[ 0 10 20 30 40 50 60 70]'},
  {id: 'grid', inHelp: 'cuda.grid', group: KERNEL, name: 'cuda.grid(1)', find: /cuda\.grid\(1\)/, what: 'Gives a thread its own number. The first thread gets 0.', example: 'i = cuda.grid(1)\nout[i] = 10 * i', note: 'The numbers go on from block to block. With [2, 4] they are 0 to 7.',
    manual: 'Numba', docs: NUMBA + 'kernel.html#numba.cuda.grid', words: 'index', trial: START + '@cuda.jit\ndef store(out):\n    i = cuda.grid(1)\n    out[i] = 10 * i\n\nout = cuda.to_device(np.zeros(8, np.int32))\nstore[2, 4](out)\nprint(out.copy_to_host())', shows: '[ 0 10 20 30 40 50 60 70]'},
  {id: 'laneid', inHelp: 'cuda.laneid', group: KERNEL, name: 'cuda.laneid', find: /cuda\.laneid/, what: 'Gives the place of a thread in its warp, from 0 to 31.', example: 'lane[i] = cuda.laneid', note: 'The places start again at 0 in every warp, and in every block.',
    manual: 'Numba', docs: NUMBA + 'kernel.html#numba.cuda.laneid', words: 'index', trial: START + '@cuda.jit\ndef place(lane):\n    i = cuda.grid(1)\n    lane[i] = cuda.laneid\n\nlane = cuda.to_device(np.zeros(40, np.int32))\nplace[1, 40](lane)\nprint(lane.copy_to_host()[28:])', shows: '[28 29 30 31  0  1  2  3  4  5  6  7]'},
  {id: 'to-device', group: MOVE, name: 'cuda.to_device(array)', find: /cuda\.to_device\(/, what: 'Copies an array to the GPU’s memory and gives you the GPU’s array.', example: 'out = cuda.to_device(values)', note: 'The array in the CPU’s memory stays as it is.',
    manual: 'Numba', docs: NUMBA + 'memory.html#numba.cuda.to_device', words: 'send upload', trial: STORE + 'values = np.zeros(4, np.int32)\nout = cuda.to_device(values)\nstore[1, 4](out)\nprint(values)', shows: '[0 0 0 0]'},
  {id: 'to-host', group: MOVE, name: 'array.copy_to_host()', find: /\.copy_to_host\(\)/, what: 'Copies a GPU array back to the CPU’s memory, as a NumPy array.', example: 'print(out.copy_to_host())', note: 'Copy the result back before you print it.',
    manual: 'Numba', docs: NUMBA + 'memory.html#numba.cuda.cudadrv.devicearray.DeviceNDArray.copy_to_host', words: 'result download', trial: STORE + 'out = cuda.to_device(np.zeros(4, np.int32))\nstore[1, 4](out)\nprint(out.copy_to_host())', shows: '[ 0 10 20 30]'},
  {id: 'array-like', group: MOVE, name: 'cuda.device_array_like(array)', find: /cuda\.device_array_like\(/, what: 'Makes a GPU array with the same length and type, without copying the values.', example: 'out = cuda.device_array_like(a)', note: 'The places are not set to 0. Store a value in each place before you read it.',
    manual: 'Numba', docs: NUMBA + 'memory.html#numba.cuda.device_array_like', words: 'empty new', trial: STORE + 'a = np.zeros(4, np.int32)\nout = cuda.device_array_like(a)\nstore[1, 4](out)\nprint(out.copy_to_host())', shows: '[ 0 10 20 30]'},
  {id: 'atomic-add', inHelp: 'cuda.atomic.add', group: SHARE, name: 'cuda.atomic.add(array, place, number)', find: /cuda\.atomic\.add\(/, what: 'Adds a number to one place of an array. No other thread can change that place in between.', example: 'cuda.atomic.add(counts, 0, 1)', note: 'Use it when several threads add to the same place.',
    manual: 'Numba', docs: NUMBA + 'kernel.html#numba.cuda.atomic.add', words: 'count sum race together', trial: START + '@cuda.jit\ndef count(counts):\n    cuda.atomic.add(counts, 0, 1)\n\ncounts = cuda.to_device(np.zeros(1, np.int32))\ncount[2, 4](counts)\nprint(counts.copy_to_host())', shows: '[8]'},
  {id: 'syncthreads', inHelp: 'cuda.syncthreads', group: SHARE, name: 'cuda.syncthreads()', find: /cuda\.syncthreads\(\)/, what: 'A barrier. Each thread waits here until all threads of its block have come to this line.', example: 's[t] = 10 * t\ncuda.syncthreads()\nout[t] = s[3 - t]', note: 'Every thread of the block must come to it. Do not put it inside an if.',
    manual: 'Numba', docs: NUMBA + 'kernel.html#numba.cuda.syncthreads', words: 'barrier wait synchronize', trial: SWAP, shows: '[30 20 10  0]'},
  {id: 'shared-array', inHelp: 'cuda.shared.array', group: SHARE, name: 'cuda.shared.array(length, type)', find: /cuda\.shared\.array\(/, what: 'Makes an array in shared memory. Each block has its own.', example: 's = cuda.shared.array(4, np.int32)', note: 'Its places are not set to 0. Store a value in each place before you read it.',
    manual: 'Numba', docs: NUMBA + 'kernel.html#numba.cuda.shared.array', words: 'block small fast', trial: SWAP, shows: '[30 20 10  0]'},
  {id: 'thread-index', inHelp: 'cuda.threadIdx', group: KERNEL, name: 'cuda.threadIdx.x', find: /cuda\.threadIdx\.x/, what: 'The number of the thread inside its own block.', example: 't = cuda.threadIdx.x', note: 'It starts at 0 in every block.',
    manual: 'Numba', docs: NUMBA + 'kernel.html#numba.cuda.threadIdx', words: 'index', trial: START + '@cuda.jit\ndef store(out):\n    i = cuda.grid(1)\n    t = cuda.threadIdx.x\n    out[i] = t\n\nout = cuda.to_device(np.zeros(8, np.int32))\nstore[2, 4](out)\nprint(out.copy_to_host())', shows: '[0 1 2 3 0 1 2 3]'},
  {id: 'shuffle-down', inHelp: 'cuda.shfl_down_sync', group: SHARE, name: 'cuda.shfl_down_sync(mask, value, step)', find: /cuda\.shfl_down_sync\(/, what: 'Gives each thread of a warp the value of the thread step places further on in the same warp.', example: 'w = cuda.shfl_down_sync(0xffffffff, v, 1)', note: 'The mask 0xffffffff says that all 32 threads of the warp take part. A thread near the end of the warp gets its own value back.',
    manual: 'Numba', docs: NUMBA + 'kernel.html#warp-intrinsics', words: 'warp pass exchange shuffle', trial: START + '@cuda.jit\ndef next_one(a, out):\n    t = cuda.threadIdx.x\n    v = a[t]\n    w = cuda.shfl_down_sync(0xffffffff, v, 1)\n    out[t] = w\n\na = cuda.to_device(np.arange(32, dtype=np.int32))\nout = cuda.device_array_like(a)\nnext_one[1, 32](a, out)\nprint(out.copy_to_host()[28:])', shows: '[29 30 31 31]'},
  {id: 'thread-index-y', inHelp: 'cuda.threadIdx', group: KERNEL, name: 'cuda.threadIdx.y', find: /cuda\.threadIdx\.y/, what: 'The second number of the thread inside its block, when the block has two numbers for its size.', example: 'y = cuda.threadIdx.y', note: 'A launch such as [1, (4, 2)] gives blocks of 4 × 2 threads. The threads are numbered x first, then y, and each 32 in turn make one warp. When the width is a multiple of 32, each warp holds one y.',
    manual: 'Numba', docs: NUMBA + 'kernel.html#numba.cuda.threadIdx', words: 'index two 2D rows', trial: START + '@cuda.jit\ndef store(out):\n    x = cuda.threadIdx.x\n    y = cuda.threadIdx.y\n    out[y, x] = 10 * y + x\n\nout = cuda.to_device(np.zeros((2, 4), np.int32))\nstore[1, (4, 2)](out)\nprint(out.copy_to_host())', shows: '[[ 0  1  2  3]\n [10 11 12 13]]'},
  {id: 'block-index', inHelp: 'cuda.blockIdx', group: KERNEL, name: 'cuda.blockIdx.x', find: /cuda\.blockIdx\.x/, what: 'The number of the block that the thread belongs to.', example: 'b = cuda.blockIdx.x', note: 'All threads of a block have the same number here.',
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
  {id: 'atomic-max', inHelp: 'cuda.atomic.max', group: SHARE, name: 'cuda.atomic.max(array, place, number)', find: /cuda\.atomic\.max\(/, what: 'Keeps the larger of a number and one place of an array in that place. No other thread can change that place in between.', example: 'cuda.atomic.max(big, 0, s[i])', note: 'Use it when several threads look for the largest number.',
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
  {id: 'astype', group: ARRAY, name: 'array.astype(type)', find: /\.astype\(/, what: 'Gives a copy of the array with its numbers in another type.', example: 'b = a.astype(np.float32)', note: 'The array itself stays as it is.',
    manual: 'NumPy', docs: NUMPY + 'generated/numpy.ndarray.astype.html', words: 'convert type float32', trial: START + 'a = np.ones(3)\nb = a.astype(np.float32)\nprint(a.dtype, b.dtype, b)', shows: 'float64 float32 [1. 1. 1.]'},
  {id: 'np-empty', group: ARRAY, name: 'np.empty(length, type)', find: /np\.empty\(/, what: 'Makes an array without setting its values. Set them before you read them.', example: 'x = np.empty(4, np.float32)\nx[:] = 1',
    manual: 'NumPy', docs: NUMPY + 'generated/numpy.empty.html', words: 'new allocate', trial: START + 'x = np.empty(4, np.float32)\nx[:] = 1\nprint(x)', shows: '[1. 1. 1. 1.]'},
  {id: 'np-arange', group: ARRAY, name: 'np.arange(start, stop)', find: /np\.arange\(/, what: 'Makes an array of the whole numbers from start up to stop, without stop itself.', example: 'x = np.arange(1, 5)',
    manual: 'NumPy', docs: NUMPY + 'generated/numpy.arange.html', words: 'range numbers', trial: START + 'x = np.arange(1, 5)\nprint(x)', shows: '[1 2 3 4]'},
  {id: 'np-concatenate', group: ARRAY, name: 'np.concatenate((a, b))', find: /np\.concatenate\(/, what: 'Joins arrays into one: first the values of a, then those of b.', example: 'print(np.concatenate((y, z)))',
    manual: 'NumPy', docs: NUMPY + 'generated/numpy.concatenate.html', words: 'join append', trial: START + 'y = np.array([1, 2])\nz = np.array([7, 8])\nprint(np.concatenate((y, z)))', shows: '[1 2 7 8]'},
  {id: 'select-device', inHelp: 'cuda.select_device', group: TWO, name: 'cuda.select_device(number)', find: /cuda\.select_device\(/, what: 'Selects a GPU by its number. The first GPU is 0.', example: 'cuda.select_device(1)', note: 'Later copies and kernels go to that GPU, until the program selects another one.',
    manual: 'Numba', docs: NUMBA + 'host.html#numba.cuda.select_device', words: 'device choose gpu', trial: START + 'cuda.select_device(1)\nb = cuda.to_device(np.array([5, 6]))\nprint(b.copy_to_host())', shows: '[5 6]'},
  {id: 'current-context', inHelp: 'cuda.current_context', group: TWO, name: 'cuda.current_context()', find: /cuda\.current_context\(\)/, what: 'Gives the context of the selected GPU: its state, with its memory.', example: 'g0 = cuda.current_context()', note: 'Give the handle of the context to enable_peer_access.',
    manual: 'Numba', docs: NUMBA + 'host.html#numba.cuda.current_context', words: 'context state', trial: PAIR + 'print(g0 is g1)', shows: 'False'},
  {id: 'peer-access', helpAs: 'g1.enable_peer_access', inHelp: 'context.enable_peer_access', object: 'numba.cuda.cudadrv.driver.Context.enable_peer_access', group: TWO, name: 'context.enable_peer_access(handle)', find: /\.enable_peer_access\(/, what: 'Lets the selected GPU read the other GPU’s memory: that of the GPU that the handle names.', example: 'g1.enable_peer_access(g0.handle)', note: 'Call it with the GPU selected that gets the copy.',
    manual: 'Numba', docs: NUMBA + 'host.html#device-management', words: 'peer access copy between', trial: PAIR + 'g1.enable_peer_access(g0.handle)\nb = cuda.device_array_like(a)\nb.copy_to_device(a)\nprint(b.copy_to_host())', shows: '[1 2 3]'},
  {id: 'copy-to-device', group: TWO, name: 'array.copy_to_device(other)', find: /\.copy_to_device\(/, what: 'Copies the values of other into this GPU array. Other can be on the CPU or on a GPU.', example: 'b.copy_to_device(a)', note: 'From another GPU, the GPU of b needs peer access.',
    manual: 'Numba', docs: NUMBA + 'memory.html#numba.cuda.cudadrv.devicearray.DeviceNDArray.copy_to_device', words: 'copy peer move', trial: PAIR + 'g1.enable_peer_access(g0.handle)\nb = cuda.device_array_like(a)\nb.copy_to_device(a)\nprint(b.copy_to_host())', shows: '[1 2 3]'},
  {id: 'device-array', group: MOVE, name: 'cuda.device_array(length, type)', find: /cuda\.device_array\(/, what: 'Makes a GPU array of this length and type, without copying any values.', example: 'd = cuda.device_array(4, np.float32)', note: 'The places are not set to 0.',
    manual: 'Numba', docs: NUMBA + 'memory.html#numba.cuda.device_array', words: 'empty new allocate', trial: START + 'd = cuda.device_array(4, np.float32)\nprint(d.shape)', shows: '(4,)'},
  {id: 'managed-array', group: MOVE, name: 'cuda.managed_array(length, type)', find: /cuda\.managed_array\(/, what: 'Makes an array that the CPU and the GPU both use, with no copy in the program. The GPU’s driver moves its pages between the two memories, and here the runtime’s model does.', example: 'm = cuda.managed_array(4, np.float32)', note: 'Let the CPU wait for the GPU before it uses the array after a kernel.',
    manual: 'Numba', docs: NUMBA + 'memory.html#numba.cuda.managed_array', words: 'unified shared both pages', trial: START + 'm = cuda.managed_array(4, np.float32)\nm[:] = 1\nprint(m)', shows: '[1. 1. 1. 1.]'},
  {id: 'event', inHelp: 'cuda.event', group: TIME, name: 'cuda.event()', find: /cuda\.event\(\)/, what: 'Makes an event: a mark that the GPU reaches when the work before it is done.', example: 'a = cuda.event()', note: 'Two events give the time of the work between them.',
    manual: 'Numba', docs: NUMBA + 'host.html#events', words: 'time measure timer', trial: TIMED + 'print(type(a).__name__)', shows: 'Event'},
  {id: 'record', helpAs: 'a.record', inHelp: 'event.record', object: 'numba.cuda.cudadrv.driver.Event.record', group: TIME, name: 'event.record()', find: /\.record\(/, what: 'Puts the event in a stream. The GPU reaches it when the work before it is done.', example: 'a.record()', note: 'Without a stream, it goes in the default stream, after all work so far.',
    manual: 'Numba', docs: NUMBA + 'host.html#numba.cuda.cudadrv.driver.Event.record', words: 'time mark', trial: TIMED + 'print("recorded")', shows: 'recorded'},
  {id: 'synchronize', inHelp: 'cuda.synchronize', helpExample: 'cuda.synchronize()', group: TIME, name: 'synchronize()', find: /\.synchronize\(\)/, what: 'The CPU waits until the work before it is done: of one event, one stream, or with cuda.synchronize() all of it.', example: 'b.synchronize()', note: 'Read a result only after its work is done.',
    manual: 'Numba', docs: NUMBA + 'host.html#numba.cuda.synchronize', words: 'wait finish done', trial: TIMED + 'cuda.synchronize()\nprint("done")', shows: 'done'},
  {id: 'elapsed', inHelp: 'cuda.event_elapsed_time', group: TIME, name: 'cuda.event_elapsed_time(a, b)', find: /cuda\.event_elapsed_time\(/, what: 'Gives the time from event a to event b, in milliseconds.', example: 'ms = cuda.event_elapsed_time(a, b)', note: 'Here the time comes from the model, not from a GPU. Synchronize b first.',
    manual: 'Numba', docs: NUMBA + 'host.html#numba.cuda.event_elapsed_time', words: 'time measure milliseconds', trial: TIMED + 'ms = cuda.event_elapsed_time(a, b)\nprint(type(ms).__name__)', shows: 'float'},
  {id: 'pinned-array', group: TIME, name: 'cuda.pinned_array(length, type)', find: /cuda\.pinned_array\(/, what: 'Makes an array in page-locked CPU memory, which the GPU can copy from directly.', example: 'h = cuda.pinned_array(4, np.float32)', note: 'Use it like a NumPy array. A copy from it needs no extra copy first.',
    manual: 'Numba', docs: NUMBA + 'memory.html#numba.cuda.pinned_array', words: 'pinned page-locked host memory', trial: START + 'h = cuda.pinned_array(4, np.float32)\nh[:] = 2\nprint(h)', shows: '[2. 2. 2. 2.]'},
  {id: 'stream', inHelp: 'cuda.stream', group: TIME, name: 'cuda.stream()', find: /cuda\.stream\(\)/, what: 'Makes a stream: a queue of copies and kernels that run in order.', example: 's = cuda.stream()', note: 'Work in two streams can run at the same time.',
    manual: 'Numba', docs: NUMBA + 'host.html#stream-management', words: 'queue overlap async concurrent', trial: START + 's = cuda.stream()\nd = cuda.to_device(np.ones(4), stream=s)\ns.synchronize()\nprint(d.copy_to_host())', shows: '[1. 1. 1. 1.]'},
  {id: 'to-host-into', group: TIME, name: 'array.copy_to_host(h)', find: /\.copy_to_host\(\w+/, what: 'Copies a GPU array into the CPU array h, which must have the same length. With stream=s, it goes in the stream s.', example: 'd.copy_to_host(h, stream=s)', note: 'In a stream the CPU does not wait. Synchronize before you read h.',
    manual: 'Numba', docs: NUMBA + 'memory.html#numba.cuda.cudadrv.devicearray.DeviceNDArray.copy_to_host', words: 'download async', trial: START + 's = cuda.stream()\nh = cuda.pinned_array(2, np.float32)\nd = cuda.to_device(np.ones(2, np.float32))\nd.copy_to_host(h, stream=s)\ns.synchronize()\nprint(h)', shows: '[1. 1.]'},
  {id: 'wait', helpAs: 'a.wait', inHelp: 'event.wait', object: 'numba.cuda.cudadrv.driver.Event.wait', group: TIME, name: 'event.wait(stream)', find: /\.wait\(/, what: 'The stream waits until the GPU reaches the event. The CPU goes on.', example: 'a.wait(s)', note: 'Use it when work in one stream needs the result of another.',
    manual: 'Numba', docs: NUMBA + 'host.html#numba.cuda.cudadrv.driver.Event.wait', words: 'order dependency', trial: START + 's = cuda.stream()\na = cuda.event()\na.record()\na.wait(s)\ns.synchronize()\nprint("in order")', shows: 'in order'},
  {id: 'model', group: TIME, name: 'from course import model', find: /from course import/, what: 'Gives the settings of the model that times copies, kernels and reads. Set one like this: model.kernel_us = 300.', example: 'from course import model', note: 'Each run starts with the settings of the model. This is the course’s own module.',
    manual: 'This course', docs: RUNTIME + '#timeline', words: 'settings time model numbers', trial: 'from course import model\nprint(model.copy_cost_us)', shows: '10.0'},
  {id: 'vary', group: TIME, name: 'model.vary(name, start, stop, steps=11)', find: /\.vary\(/, what: 'Asks for the time again for several values of one setting, from one run.', example: "model.vary('copy_cost_us', 0, 20, steps=5)", note: 'A chart below Output shows the time for each value.',
    manual: 'This course', docs: RUNTIME + '#timeline', words: 'chart range change', trial: "from course import model\nmodel.vary('copy_cost_us', 0, 20, steps=5)\nprint(model.copy_cost_us)", shows: '10.0'},
  {id: 'prepare', group: TIME, name: 'model.prepare(array)', find: /\.prepare\(/, what: 'Stands for the CPU’s own work on an array, such as reading and unpacking it. It gives the array back.', example: 'piece = model.prepare(piece)', note: 'It takes model.cpu_us_per_mb for each MB. A real program does real work here.',
    manual: 'This course', docs: RUNTIME + '#timeline', words: 'cpu work load decode', trial: START + 'from course import model\npiece = np.ones(2)\npiece = model.prepare(piece)\nprint(piece)', shows: '[1. 1.]'},
  {id: 'tofile', group: DISK, name: 'array.tofile(path)', find: /\.tofile\(/, what: 'Writes the bytes of an array to a file.', example: "np.arange(4, dtype=np.float32).tofile('/disk/a.bin')", note: 'Here /disk is the simulated disk.',
    manual: 'NumPy', docs: NUMPY + 'generated/numpy.ndarray.tofile.html', words: 'write save file', trial: FILE + "import os\nprint(os.path.getsize('/disk/a.bin'))", shows: '16'},
  {id: 'read', group: DISK, name: 'file.read(size)', find: /\.read\(/, what: 'Reads bytes from the file into CPU memory: size bytes, or without size the rest of the file.', example: "data = open('/disk/a.bin', 'rb').read()", note: 'Each read of a file of /disk is a read from the simulated disk.',
    manual: 'Python', docs: 'https://docs.python.org/3.12/library/io.html#io.RawIOBase.read', words: 'file load open', trial: FILE + "data = open('/disk/a.bin', 'rb').read()\nprint(len(data))", shows: '16'},
  {id: 'np-fromfile', group: DISK, name: 'np.fromfile(path, type)', find: /np\.fromfile\(/, what: 'Reads a whole file into a NumPy array of this type.', example: "a = np.fromfile('/disk/a.bin', np.float32)",
    manual: 'NumPy', docs: NUMPY + 'generated/numpy.fromfile.html', words: 'read load file', trial: FILE + "a = np.fromfile('/disk/a.bin', np.float32)\nprint(a)", shows: '[0. 1. 2. 3.]'},
  {id: 'frombuffer', group: DISK, name: 'np.frombuffer(data, type)', find: /np\.frombuffer\(/, what: 'Shows bytes as an array of numbers, without a copy.', example: 'a = np.frombuffer(data, np.float32)',
    manual: 'NumPy', docs: NUMPY + 'generated/numpy.frombuffer.html', words: 'bytes decode', trial: FILE + "data = open('/disk/a.bin', 'rb').read()\na = np.frombuffer(data, np.float32)\nprint(a)", shows: '[0. 1. 2. 3.]'},
  {id: 'read-into-gpu', group: DISK, name: 'read_into_gpu(path, array)', find: /read_into_gpu\(/, what: 'Reads a file of the simulated disk into a GPU array. With model.direct_path = True it takes the model’s direct path.', example: "read_into_gpu('/disk/a.bin', d)", note: 'The course’s own call. It stands for the read of a library such as KvikIO, which does not run here.',
    manual: 'This course', docs: RUNTIME + '#the-simulated-disk', words: 'disk file direct storage load', trial: FILE + "from course import read_into_gpu\nd = cuda.device_array(4, np.float32)\nread_into_gpu('/disk/a.bin', d)\nprint(d.copy_to_host())", shows: '[0. 1. 2. 3.]'},
];
// help() in a program shows an entry's own words too, for each entry with `inHelp`: the object's name in
// help(). `object` is its full name, where that is not "numba." and inHelp. `helpAs` is what a learner types
// for a method of their own object, as the example names it. `helpExample` is an example of the object
// itself, where the entry's example shows another call. The runtime takes these words as `docs` in its start
// config (src/machine.mjs), puts them first, and keeps Numba's own description below. Two entries of one
// object, threadIdx.x and threadIdx.y, stand together, each with its name.
// TODO when runtime.json pins the first runtime-gpu tag with the docs field (runtime-gpu#23, planned for rc.8):
// set HELP to true; reword HC-42 and content/README.md from 'waits for' to present tense; re-check LC-28 for
// the runtime text that tag distributes. If that tag is not rc.8, change the tag test in
// tests/content.test.mjs.
export const HELP = false;
const objectOf = ({inHelp, object}) => object ?? `numba.${inHelp}`;
const ownWords = ({what, note, example, helpExample = example}) =>
  `${what}${note ? ` ${note}` : ''}\n\nFor example:\n\n${helpExample.replace(/^/gm, '    ')}`;
const byObject = new Map();
for (const call of CALLS.filter(({inHelp}) => inHelp)) byObject.set(objectOf(call), [...byObject.get(objectOf(call)) ?? [], call]);
export const HELP_DOCS = Object.fromEntries([...byObject].map(([object, calls]) =>
  [object, calls.length === 1 ? ownWords(calls[0]) : calls.map(call => `${call.name}: ${ownWords(call)}`).join('\n\n')]));
// The sentence that Manuals adds to an entry's note.
const WHAT_IS = {a: 'an event', g1: 'a context'};
export const helpHint = ({inHelp, helpAs}) => helpAs ?
  `In your program, help(${helpAs}) shows this too, where ${helpAs.split('.')[0]} is ${WHAT_IS[helpAs.split('.')[0]]}.` :
  `In your program, help(${inHelp}) shows this too.`;
const withHint = ({inHelp, object, helpAs, helpExample, ...call}) => HELP && inHelp ?
  {...call, note: [call.note, helpHint({inHelp, helpAs})].filter(Boolean).join(' ')} : call;
const units = COURSE.chapters.flatMap(({units}) => units);
// Not the solution: a list that has a call more than the page would give the answer away.
const programs = ({program = '', fix}) => `${program}\n${fix.program}`;
const usedIn = ({find}) => units.filter(unit => find.test(programs(unit)));
// A call that a lesson teaches in its answer, such as event.wait, is first used there.
const answers = ({fix}) => (fix.solution ?? []).map(([, to]) => to).join('\n');
const first = call => usedIn(call)[0] ?? units.find(unit => call.find.test(answers(unit)));
const place = unit => unit.isTask ? `the task of chapter ${unit.chapter.number}` : `lesson ${unit.number}`;
// The pages of the manual set (manuals/index.json), by their address online. An entry whose page is here
// opens it, at the part its link names, and leaves the link out: the page here is the version the runtime runs.
// Numba's kernel.html and host.html are not shipped, on the owner's rule that NVIDIA's documentation is never
// copied: kernel.html holds passages from it, and host.html needs Numba's driver.py, whose docstrings follow it in
// places (manuals/LICENCES.md). Their entries keep their links to the pinned 0.68.1 pages.
const SHIPPED = {[NUMBA + 'memory.html']: 'numba-memory',
  'https://docs.python.org/3.12/library/math.html': 'python-math',
  ...Object.fromEntries(['ones', 'array', 'zeros', 'full', 'arange', 'isclose', 'concatenate', 'ndarray.size', 'ndarray.sum', 'ndarray.reshape', 'ndarray.round']
    .map(name => [`${NUMPY}generated/numpy.${name}.html`, `numpy.${name}`]))};
export const shipped = ({docs, ...call}) => {
  const [address, anchor] = docs.split('#'), page = SHIPPED[address];
  return page ? {...call, page, ...(anchor ? {anchor} : {})} : {...call, docs};
};
export const REFERENCE = {
  calls: CALLS.map(({find, trial, shows, ...call}) => shipped(withHint({...call, first: place(first({find}))}))),
  manuals: [
    {name: 'Numba', version: '0.68.1', docs: 'https://numba.readthedocs.io/en/0.68.1/cuda/index.html'},
    {name: 'NumPy', version: '2.0.2', docs: 'https://numpy.org/doc/2.0/'},
    {name: 'Python', version: '3.12.7', docs: 'https://docs.python.org/3.12/'},
    {name: 'This course', version: 'runtime-gpu v0.1.0-rc.7', docs: RUNTIME},
  ],
  limits: {title: 'Calls that do not work here', items: ['The Numba manual also describes calls that this simulated GPU does not have. The course does not use them.', 'Examples are cuda.mapped_array and cuda.managed_array.']},
  // A project lists the calls of all its steps: its goals name them.
  lessons: Object.fromEntries([...units.map(unit => [unit.key, programs(unit)]), ...COURSE.projects.map(({key, steps}) => [key, steps.map(({program, answer}) => `${program}\n${answer}`).join('\n')])]
    .map(([key, text]) => [key, CALLS.filter(({find}) => find.test(text)).map(({id}) => id)])),
};
