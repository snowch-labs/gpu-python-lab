# Manual pages: licence evidence (draft, in progress)

Preparation for shipping third-party manual pages inline and offline, as Network Lab does.
Nothing here is shipped yet: the site and lessons are unchanged. These are technical
findings for an independent licensing review, not legal advice.

The owner approved inline pages from the Numba, NumPy and Python documentation on
2026-12-28. NVIDIA's CUDA documentation stays link-only: nothing from it is copied here.

## 1. Pages the Manuals panel links to

From `content/manuals.mjs` (the lessons themselves link to no upstream manual page).

| Upstream page | Anchors linked | Calls |
| --- | --- | --- |
| Numba 0.68.1 `cuda-reference/kernel.html` | `numba.cuda.jit`, `dispatcher-objects`, `numba.cuda.grid`, `numba.cuda.laneid`, `numba.cuda.threadIdx` (twice), `numba.cuda.blockIdx`, `numba.cuda.atomic.add`, `numba.cuda.atomic.max`, `numba.cuda.syncthreads`, `numba.cuda.shared.array` | 11 |
| Numba 0.68.1 `cuda-reference/memory.html` | `numba.cuda.to_device`, `numba.cuda.device_array_like`, `numba.cuda.cudadrv.devicearray.DeviceNDArray.copy_to_host`, `…DeviceNDArray.copy_to_device` | 4 |
| Numba 0.68.1 `cuda-reference/host.html` | `numba.cuda.select_device`, `numba.cuda.current_context`, `device-management` | 3 |
| Numba 0.68.1 `cuda-reference/intrinsics.html` | `warp-intrinsics` | 1 (`shfl_down_sync`). **This page does not exist (HTTP 404).** The anchor `warp-intrinsics` is in `kernel.html`. |
| Numba 0.68.1 `cuda/index.html` | none (the "Numba" entry of the manuals list) | – |
| NumPy 2.0 `reference/generated/numpy.{ones,array,zeros,full,isclose,arange,concatenate}.html` | page only | 7 |
| NumPy 2.0 `reference/generated/numpy.ndarray.{size,sum,reshape,round}.html` | page only | 4 |
| NumPy 2.0 `reference/arrays.scalars.html` | `numpy.int8`, `numpy.int32`, `numpy.int64`, `numpy.float32`, `numpy.float64` | 5 |
| NumPy 2.0 `index.html` | none (the "NumPy" entry of the manuals list) | – |
| Python 3.12 `library/math.html` | `math.exp` | 1 |
| Python 3.12 `index.html` | none (the "Python" entry of the manuals list) | – |

All the other anchors were checked against the online pages on 2026-12-28 and exist.

Status: the pins, per-page evidence and build trial follow in the next commits.
