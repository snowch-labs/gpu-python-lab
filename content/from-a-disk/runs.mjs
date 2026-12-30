// SPDX-License-Identifier: MIT
// The modelled timelines that step 3 of this chapter's lessons draws: the bars of one run of each
// program, in microseconds, rounded to 0.1. They come from the model of runtime-gpu v0.1.0-rc.7 with
// its declared numbers, not from a GPU. The browser tests run each program and check its total.
export const RUNS = {
  "through_the_cpu": {total: 176.0, rows: {"cpu":[[118.7,125.3,"disk"],[125.3,131.8,"copy"],[176.0,176.0,"copy"]],"disk":[[0,118.7,"disk"]],"in":[[131.8,146.0,"copy",0]],"out":[[166.0,176.0,"copy",0]],"sm":[[146.0,166.0,"kernel",0]]}},
  "direct_path": {total: 148.7, rows: {"cpu":[[148.7,148.7,"copy"]],"disk":[[0,118.7,"direct"]],"out":[[138.7,148.7,"copy",0]],"sm":[[118.7,138.7,"kernel",0]]}},
  "direct_path_cpu": {total: 176.0, rows: {"cpu":[[118.7,125.3,"disk"],[125.3,131.8,"copy"],[176.0,176.0,"copy"]],"disk":[[0,118.7,"disk"]],"in":[[131.8,146.0,"copy",0]],"out":[[166.0,176.0,"copy",0]],"sm":[[146.0,166.0,"kernel",0]]}},
  "read_once": {total: 724.3, rows: {"cpu":[[0,6.6,"copy"],[724.3,724.3,"copy"]],"disk":[[20.7,139.4,"direct"],[159.4,278.2,"direct"],[298.2,416.9,"direct"],[436.9,555.6,"direct"],[575.6,694.3,"direct"]],"in":[[6.6,20.7,"copy",0]],"out":[[714.3,724.3,"copy",0]],"sm":[[139.4,159.4,"kernel",0],[278.2,298.2,"kernel",0],[416.9,436.9,"kernel",0],[555.6,575.6,"kernel",0],[694.3,714.3,"kernel",0]]}},
  "read_once_kept": {total: 249.4, rows: {"cpu":[[0,6.6,"copy"],[249.4,249.4,"copy"]],"disk":[[20.7,139.4,"direct"]],"in":[[6.6,20.7,"copy",0]],"out":[[239.4,249.4,"copy",0]],"sm":[[139.4,159.4,"kernel",0],[159.4,179.4,"kernel",0],[179.4,199.4,"kernel",0],[199.4,219.4,"kernel",0],[219.4,239.4,"kernel",0]]}},
};
