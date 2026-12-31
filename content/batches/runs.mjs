// SPDX-License-Identifier: MIT
// The modelled timeline that step 3 of "Collate a batch" draws: the bars of one run of its program, in
// microseconds, rounded to 0.1. They come from the model of runtime-gpu v0.1.0-rc.7 with its declared
// numbers, not from a GPU. The browser tests run the program and check its total.
export const RUNS = {
  "gather": {total: 189.9, rows: {"cpu":[[0,0.2,"copy"],[10.3,10.5,"copy"],[20.7,20.9,"copy"],[31.0,31.2,"copy"],[41.3,41.5,"copy"],[51.7,51.9,"copy"],[62.0,62.2,"copy"],[72.3,72.5,"copy"],[82.7,82.9,"copy"],[93.0,93.2,"copy"],[103.3,103.6,"copy"],[113.7,113.9,"copy"],[124.0,124.2,"copy"],[134.4,134.6,"copy"],[144.7,144.9,"copy"],[155.0,155.2,"copy"],[165.4,177.9,"cpu"]],"in":[[0.2,10.3,"copy",0],[10.5,20.7,"copy",0],[20.9,31.0,"copy",0],[31.2,41.3,"copy",0],[41.5,51.7,"copy",0],[51.9,62.0,"copy",0],[62.2,72.3,"copy",0],[72.5,82.7,"copy",0],[82.9,93.0,"copy",0],[93.2,103.3,"copy",0],[103.6,113.7,"copy",0],[113.9,124.0,"copy",0],[124.2,134.4,"copy",0],[134.6,144.7,"copy",0],[144.9,155.0,"copy",0],[155.2,165.4,"copy",0],[177.9,189.9,"copy",0]]}},
};
