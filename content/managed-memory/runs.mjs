// SPDX-License-Identifier: MIT
// The modelled timelines that step 3 of this chapter's lessons draws: the bars of one run of each
// program, in microseconds, rounded to 0.1. They come from the model of runtime-gpu v0.1.0-rc.7 with
// its declared numbers, not from a GPU. A bar of kind migrate is pages of managed memory that move.
export const RUNS = {
  "one_array": {total: 196.6, rows: {"in":[[0,88.3,"migrate",0]],"out":[[108.3,196.6,"migrate"]],"sm":[[88.3,108.3,"kernel",0]]}},
  "one_array_copies": {total: 82.9, rows: {"cpu":[[0,13.1,"copy"],[69.8,82.9,"copy"]],"in":[[13.1,31.4,"copy",0]],"out":[[51.4,69.8,"copy",0]],"sm":[[31.4,51.4,"kernel",0]]}},
  "wait_every": {total: 589.9, rows: {"in":[[0,88.3,"migrate",0],[196.6,285,"migrate",0],[393.3,481.6,"migrate",0]],"out":[[108.3,196.6,"migrate"],[305,393.3,"migrate"],[501.6,589.9,"migrate"]],"sm":[[88.3,108.3,"kernel",0],[285,305,"kernel",0],[481.6,501.6,"kernel",0]]}},
  "wait_once": {total: 236.6, rows: {"in":[[0,88.3,"migrate",0]],"out":[[148.3,236.6,"migrate"]],"sm":[[88.3,108.3,"kernel",0],[108.3,128.3,"kernel",0],[128.3,148.3,"kernel",0]]}},
};
