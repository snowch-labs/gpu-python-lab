// SPDX-License-Identifier: MIT
// The modelled timelines that step 3 of this chapter's lessons draws: the bars of one run of each
// program, in microseconds, rounded to 0.1. They come from the model of runtime-gpu v0.1.0-rc.7 with
// its declared numbers, not from a GPU. The browser tests run each program and check its total.
export const RUNS = {
  "pinned": {total: 496.0, rows: {"cpu":[[0,209.7,"copy"]],"in":[[209.7,352.9,"copy",0],[352.9,496.0,"copy",0]]}},
  "two_streams": {total: 193.3, rows: {"in":[[0,14.2,"copy",0],[48.3,62.5,"copy",0],[96.6,110.8,"copy",0],[145.0,159.1,"copy",0]],"out":[[34.2,48.3,"copy",0],[82.5,96.6,"copy",0],[130.8,145.0,"copy",0],[179.1,193.3,"copy",0]],"sm":[[14.2,34.2,"kernel",0],[62.5,82.5,"kernel",0],[110.8,130.8,"kernel",0],[159.1,179.1,"kernel",0]]}},
  "two_streams_fixed": {total: 116.6, rows: {"in":[[0,14.2,"copy",1],[14.2,28.3,"copy",2],[48.3,62.5,"copy",1],[68.3,82.5,"copy",2]],"out":[[34.2,48.3,"copy",1],[54.2,68.3,"copy",2],[82.5,96.6,"copy",1],[102.5,116.6,"copy",2]],"sm":[[14.2,34.2,"kernel",1],[34.2,54.2,"kernel",2],[62.5,82.5,"kernel",1],[82.5,102.5,"kernel",2]]}},
  "missing_wait": {total: 34.2, rows: {"in":[[0,14.2,"copy",1]],"out":[[20,34.2,"copy",2]],"sm":[[0,20,"kernel",2]]}},
  "missing_wait_waited": {total: 48.3, rows: {"in":[[0,14.2,"copy",1]],"out":[[34.2,48.3,"copy",2]],"sm":[[14.2,34.2,"kernel",2]]}},
};
