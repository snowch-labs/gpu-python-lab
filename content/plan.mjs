// SPDX-License-Identifier: MIT
// Every chapter of the course in order, by part, also the ones that are not written yet. The
// home page is made from this list. A chapter is a link when course.mjs has a chapter with the
// same folder, and then its title and summary come from there. Any other chapter needs a title
// and a summary here, and the page shows it as plain text, marked Planned. A chapter's number is
// its place in this list. The project of a part is not a chapter: course.mjs lists it.
export const PLAN = [
  {title: 'How a GPU works', summary: 'Write small GPU programs, and see which part of the GPU does what.', chapters: [
    {folder: 'first-gpu-programs'},
    {folder: 'side-by-side'},
    {folder: 'working-together'},
    {folder: 'finding-faults'},
    {folder: 'patterns'},
    {folder: 'inside-the-gpu'},
  ]},
  {title: 'Faster programs', summary: 'Get the same result with less work for the GPU.', chapters: [
    {folder: 'memory-requests'},
    {folder: 'less-work'},
    {folder: 'comparing'},
  ]},
  {title: 'Getting data to the GPU', summary: 'Find where a program waits for its data, measure it in a model of the machine, see what removes the wait, and how to find it on your own machine.', chapters: [
    {folder: 'where-the-time-goes'},
    {folder: 'while-it-copies'},
    {folder: 'from-a-disk'},
  ]},
  {title: 'Two GPUs', summary: 'Split one job over two GPUs, and put the results together.', chapters: [
    {folder: 'two-gpus'},
    {folder: 'exchanging'},
  ]},
  {title: 'Language models', summary: 'Write the steps of a small language model as GPU programs.', chapters: [
    {folder: 'attention'},
    {folder: 'keep-and-reuse'},
    {folder: 'again-and-again'},
  ]},
  {title: 'Batching data for a model', summary: 'Feed a model batch after batch: profile the whole program, choose the size of a batch, and let managed memory move the data.', chapters: [
    {folder: 'whole-program', title: 'Profiling a whole program', summary: 'Find the part of the machine that decides the time, time each part with events, and speed up the part that counts.'},
    {folder: 'batches', title: 'Batches', summary: 'Choose the size of a batch, handle a short last batch, and gather a batch before one copy.'},
    {folder: 'managed-memory', title: 'Managed memory', summary: 'Use one array on the CPU and the GPU, see its pages move, and wait once instead of every step.'},
  ]},
];
