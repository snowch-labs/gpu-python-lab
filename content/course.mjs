// SPDX-License-Identifier: MIT
// The course's contents, in order. The home page, the chapter pages, the links between lessons
// and their numbers all come from this list. A lesson is data. README.md in this folder
// describes it. The pages load the lessons from here too.
import {HOW} from './how.mjs';
import {PLAN} from './plan.mjs';
import firstValue from './first-gpu-programs/first-value.mjs';
import ownPlace from './first-gpu-programs/own-place.mjs';
import endOfArray from './first-gpu-programs/end-of-array.mjs';
import shareWork from './first-gpu-programs/share-work.mjs';
import cutIntoWarps from './side-by-side/cut-into-warps.mjs';
import readAndWrite from './first-gpu-programs/read-and-write.mjs';
import brighten from './first-gpu-programs/brighten.mjs';
import lostCounts from './side-by-side/lost-counts.mjs';
import countByKind from './side-by-side/count-by-kind.mjs';
import moveTogether from './side-by-side/move-together.mjs';
import waitAtAnIf from './side-by-side/wait-at-an-if.mjs';
import longestLoop from './side-by-side/longest-loop.mjs';
import warmHours from './side-by-side/warm-hours.mjs';
import anotherResult from './working-together/another-result.mjs';
import blockMemory from './working-together/block-memory.mjs';
import blockTotal from './working-together/block-total.mjs';
import skippedBarrier from './working-together/skipped-barrier.mjs';
import warmerThanAverage from './working-together/warmer-than-average.mjs';
import missingValues from './finding-faults/missing-values.mjs';
import outsideStore from './finding-faults/outside-store.mjs';
import rounding from './finding-faults/rounding.mjs';
import smallNumbers from './finding-faults/small-numbers.mjs';
import pickValues from './patterns/pick-values.mjs';
import runningTotals from './patterns/running-totals.mjs';
import keepInOrder from './patterns/keep-in-order.mjs';
import multiplyMatrices from './patterns/multiply-matrices.mjs';
import bestScores from './patterns/best-scores.mjs';
import centimetresToInches from './finding-faults/centimetres-to-inches.mjs';
import whatAWarpWaitsFor from './inside-the-gpu/what-a-warp-waits-for.mjs';
import warpsTakeTurns from './inside-the-gpu/warps-take-turns.mjs';
import roomForABlock from './inside-the-gpu/room-for-a-block.mjs';
import numbersKeptNear from './inside-the-gpu/numbers-kept-near.mjs';
import turnEachRow from './inside-the-gpu/turn-each-row.mjs';
import neighbours from './memory-requests/neighbours.mjs';
import widerNumbers from './memory-requests/wider-numbers.mjs';
import alongTheRow from './memory-requests/along-the-row.mjs';
import turnInShared from './memory-requests/turn-in-shared.mjs';
import hourlyMeans from './memory-requests/hourly-means.mjs';
import readOnce from './less-work/read-once.mjs';
import blockSize from './less-work/block-size.mjs';
import warpsTalk from './less-work/warps-talk.mjs';
import oneSum from './less-work/one-sum.mjs';
import whatHoldsItBack from './comparing/what-holds-it-back.mjs';
import theSameStart from './comparing/the-same-start.mjs';
import theSizeOfTheJob from './comparing/the-size-of-the-job.mjs';
import beforeAndAfter from './comparing/before-and-after.mjs';
import manyCopies from './where-the-time-goes/many-copies.mjs';
import howSmall from './where-the-time-goes/how-small.mjs';
import copyOnce from './where-the-time-goes/copy-once.mjs';
import joinThePieces from './where-the-time-goes/join-the-pieces.mjs';
import pinned from './while-it-copies/pinned.mjs';
import twoStreams from './while-it-copies/two-streams.mjs';
import missingWait from './while-it-copies/missing-wait.mjs';
import hideTheCopies from './while-it-copies/hide-the-copies.mjs';
import throughTheCpu from './from-a-disk/through-the-cpu.mjs';
import directPath from './from-a-disk/direct-path.mjs';
import readTheFileOnce from './from-a-disk/read-the-file-once.mjs';
import fourDays from './from-a-disk/four-days.mjs';
import ownMemory from './two-gpus/own-memory.mjs';
import splitWork from './two-gpus/split-work.mjs';
import gpuToGpu from './two-gpus/gpu-to-gpu.mjs';
import joinOnOne from './two-gpus/join-on-one.mjs';
import edgeValues from './exchanging/edge-values.mjs';
import tradeEdges from './exchanging/trade-edges.mjs';
import oneTotal from './exchanging/one-total.mjs';
import warmerThanMean from './exchanging/warmer-than-mean.mjs';
import probabilities from './attention/probabilities.mjs';
import noOverflow from './attention/no-overflow.mjs';
import lookAtOthers from './attention/look-at-others.mjs';
import wordsBefore from './attention/words-before.mjs';
import sameKeys from './keep-and-reuse/same-keys.mjs';
import promptFirst from './keep-and-reuse/prompt-first.mjs';
import eightBits from './keep-and-reuse/eight-bits.mjs';
import cacheSize from './keep-and-reuse/cache-size.mjs';
import keptWords from './keep-and-reuse/kept-words.mjs';
import countStarts from './again-and-again/count-starts.mjs';
import joinKernels from './again-and-again/join-kernels.mjs';
import experts from './again-and-again/experts.mjs';
import groupWords from './again-and-again/group-words.mjs';
import busiestPart from './whole-program/busiest-part.mjs';
import timeOnePart from './whole-program/time-one-part.mjs';
import thePartThatDecides from './whole-program/the-part-that-decides.mjs';
import profileAndFix from './whole-program/profile-and-fix.mjs';
import batchSize from './batches/batch-size.mjs';
import lastBatch from './batches/last-batch.mjs';
import collateABatch from './batches/collate-a-batch.mjs';
import batchesForAModel from './batches/batches-for-a-model.mjs';
import oneArray from './managed-memory/one-array.mjs';
import pagesThatMove from './managed-memory/pages-that-move.mjs';
import waitOnce from './managed-memory/wait-once.mjs';
import managedBatches from './managed-memory/managed-batches.mjs';
import blurPicture from './projects/blur.mjs';
import blurOnTwo from './projects/blur-on-two.mjs';
import slowKernel from './projects/slow-kernel.mjs';
import nextCharacters from './projects/next-characters.mjs';
import feedFromDisk from './projects/feed-from-disk.mjs';
import batchLoader from './projects/batch-loader.mjs';

const course = {
  name: 'GPU Programming in Python',
  mark: 'GPU',
  repository: 'https://github.com/snowch-labs/gpu-python-lab',
  heading: 'Learn GPU programming in Python',
  lead: 'A GPU, short for graphics processing unit, runs thousands of small jobs at the same time. Here you write CUDA programs in plain Python with Numba, watch what each part of the GPU does, and learn to write, check and mend programs of your own.',
  facts: ['Built on Numba, no C++ needed', 'For people who know Python functions, loops and lists', 'Nothing to install', 'No sign-up'],
  how: HOW,
  // The folder of the page that holds every lesson's rule.
  rules: 'rules',
  // The folder of the page that lists the topics of all lessons from A to Z.
  topics: 'topics',
  // Three topics that the home page names beside the link to that page.
  examples: ['KV cache', 'softmax', 'prefix sum'],
  plan: PLAN,
  chapters: [
    {folder: 'first-gpu-programs', title: 'Your first GPU programs',
      lead: 'Run code on a GPU, give each thread its own work, and copy the results back.',
      lessons: [firstValue, ownPlace, endOfArray, shareWork, readAndWrite], task: brighten},
    {folder: 'side-by-side', title: 'Threads side by side',
      lead: 'See how an SM cuts a block into warps, let the threads of a warp count together, and see what happens when they take different ways.',
      lessons: [cutIntoWarps, moveTogether, lostCounts, countByKind, waitAtAnIf, longestLoop], task: warmHours},
    {folder: 'working-together', title: 'Threads that work together',
      lead: 'Make threads wait for each other, and give each block a small memory of its own.',
      lessons: [anotherResult, blockMemory, blockTotal, skippedBarrier], task: warmerThanAverage},
    {folder: 'finding-faults', title: 'Finding faults in a kernel',
      lead: 'Find a value that is missing, and tell a rounding difference from a fault.',
      lessons: [missingValues, outsideStore, rounding, smallNumbers], task: centimetresToInches},
    {folder: 'patterns', title: 'Patterns that programs share',
      lead: 'Pick values, keep some of them in order, and multiply matrices.',
      lessons: [pickValues, runningTotals, keepInOrder, multiplyMatrices], task: bestScores},
    {folder: 'inside-the-gpu', title: 'Inside the GPU',
      lead: 'See what a warp waits for, how warps take turns, and where blocks and numbers find a place.',
      lessons: [whatAWarpWaitsFor, warpsTakeTurns, roomForABlock, numbersKeptNear], task: turnEachRow},
    {folder: 'memory-requests', title: 'Fewer trips to memory',
      lead: 'Arrange the data so that a warp reads it with few requests to memory.',
      lessons: [neighbours, widerNumbers, alongTheRow, turnInShared], task: hourlyMeans},
    {folder: 'less-work', title: 'Read once and fill the warps',
      lead: 'Read a value once, fill the warps, and let the threads of a warp pass values to each other.',
      lessons: [readOnce, blockSize, warpsTalk], task: oneSum},
    {folder: 'comparing', title: 'Comparing two programs fairly',
      lead: 'Find out what holds a kernel back, and give two versions the same start and the size of the real job.',
      lessons: [whatHoldsItBack, theSameStart, theSizeOfTheJob], task: beforeAndAfter},
    {folder: 'where-the-time-goes', title: 'Where does the time go?',
      lead: 'Find where a program waits for its data in a model of a machine, count the copies, and keep data on the GPU.',
      lessons: [manyCopies, howSmall, copyOnce], task: joinThePieces},
    {folder: 'while-it-copies', title: 'Copy while the GPU works',
      lead: 'Copy from pinned memory, let copies and kernels overlap in streams, and order the streams with events.',
      lessons: [pinned, twoStreams, missingWait], task: hideTheCopies},
    {folder: 'from-a-disk', title: 'From a disk',
      lead: 'Follow a file from the disk to the GPU, through the CPU or along the direct path, and read it once.',
      lessons: [throughTheCpu, directPath, readTheFileOnce], task: fourDays},
    {folder: 'two-gpus', title: 'Two GPUs, two memories',
      lead: 'Split the work, join the results, and copy from one GPU to the other.',
      lessons: [ownMemory, splitWork, gpuToGpu], task: joinOnOne},
    {folder: 'exchanging', title: 'Exchanging results between GPUs',
      lead: 'Let two GPUs trade the edges of their work, and share one total.',
      lessons: [edgeValues, tradeEdges, oneTotal], task: warmerThanMean},
    {folder: 'attention', title: 'Attention',
      lead: 'Let each word look at the other words, and turn scores into probabilities.',
      lessons: [probabilities, noOverflow, lookAtOthers], task: wordsBefore},
    {folder: 'keep-and-reuse', title: 'The KV cache',
      lead: 'Keep the keys and values that the next word needs again, start with the whole prompt at once, and work out how many words fit in memory.',
      lessons: [sameKeys, promptFirst, eightBits, cacheSize], task: keptWords},
    {folder: 'again-and-again', title: 'Fewer kernel launches',
      lead: 'Count the launches of each step, join small kernels, and group the words of each expert so that it starts once.',
      lessons: [countStarts, joinKernels, experts], task: groupWords},
    {folder: 'whole-program', title: 'Profiling a whole program',
      lead: 'Find the busiest part of the machine, time each part with events, and speed up the part that counts.',
      lessons: [busiestPart, timeOnePart, thePartThatDecides], task: profileAndFix},
    {folder: 'batches', title: 'Batches',
      lead: 'Choose the size of a batch, handle a short last batch, and collate a batch before one copy.',
      lessons: [batchSize, lastBatch, collateABatch], task: batchesForAModel},
    {folder: 'managed-memory', title: 'Managed memory',
      lead: 'Use one array on the CPU and the GPU, see its pages move, and wait once instead of every step.',
      lessons: [oneArray, pagesThatMove, waitOnce], task: managedBatches},
  ],
  // The optional project at the end of a part, in a row of its own. `part` is the place of the part in plan.mjs, from 0.
  projects: [blurPicture, slowKernel, feedFromDisk, blurOnTwo, nextCharacters, batchLoader],
};

// A chapter's number is its place in the plan, and a lesson's number is its place in the chapter.
const planned = PLAN.flatMap(part => part.chapters.map(({folder}) => folder));
for (const chapter of course.chapters) {
  chapter.number = planned.indexOf(chapter.folder) + 1;
  chapter.units = [...chapter.lessons, chapter.task].map((unit, i) => ({...unit, chapter, folder: unit.id, key: `${chapter.folder}/${unit.id}`, isTask: unit.kind === 'task',
    number: unit.kind === 'task' ? null : `${chapter.number}.${i + 1}`}));
}
// A project is one program in steps. Each step is a program to write and check, as a chapter task is.
for (const project of course.projects) {
  Object.assign(project, {folder: project.id, key: `projects/${project.id}`, isProject: true});
  project.steps = project.steps.map((step, i) => ({...step, number: i + 1, program: i ? project.steps[i - 1].answer : step.program}));
}
export const COURSE = course;
export const nameOf = unit => unit.isTask ? `Chapter task: ${unit.title}` : `${unit.number} ${unit.title}`;
export const unitOf = key => course.chapters.flatMap(chapter => chapter.units).find(unit => unit.key === key);
