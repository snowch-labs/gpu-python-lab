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
    {folder: 'working-together', title: 'Threads that work together', summary: 'Make threads wait for each other, and share a small memory inside a block.'},
    {folder: 'finding-faults', title: 'Finding faults in a kernel', summary: 'Find a value that is missing, and tell a rounding difference from a fault.'},
    {folder: 'patterns', title: 'Patterns that programs share', summary: 'Pick values, keep some of them in order, and multiply matrices.'},
    {folder: 'inside-the-gpu', title: 'Inside the GPU', summary: 'Follow one program through every part of the GPU.'},
  ]},
  {title: 'Faster programs', summary: 'Get the same result with less work for the GPU.', chapters: [
    {folder: 'memory-requests', title: 'Fewer trips to memory', summary: 'Arrange the data so that a warp reads it with fewer requests to memory.'},
    {folder: 'less-work', title: 'Read once and fill the warps', summary: 'Read a value once, fill the warps, and let the threads of a warp pass values.'},
    {folder: 'comparing', title: 'Comparing two programs fairly', summary: 'Find out what holds a kernel back, and compare two versions.'},
  ]},
  {title: 'Getting data to the GPU', summary: 'Find where a program waits for its data, measure it on the simulated GPU, see what removes the wait, and how to find it on your own machine.', chapters: [
    {folder: 'where-the-time-goes', title: 'Where does the time go?', summary: 'Draw the path of the data from the CPU to the GPU, guess the slow step, count the copies, and join many small copies into one.'},
    {folder: 'while-it-copies', title: 'Copy while the GPU works', summary: 'Find when the GPU waits for a copy or for the CPU, change the numbers to move the slow step, and hide copies with pinned memory and streams.'},
    {folder: 'from-a-disk', title: 'From a disk', summary: 'Follow a file from the disk through the CPU to the GPU, find what the CPU costs, and see how a direct path removes it.'},
  ]},
  {title: 'Two GPUs', summary: 'Split one job over two GPUs, and put the results together.', chapters: [
    {folder: 'two-gpus', title: 'Two GPUs, two memories', summary: 'Split the work, join the results, and copy from one GPU to the other.'},
    {folder: 'exchanging', title: 'Exchanging results between GPUs', summary: 'Let two GPUs trade the edges of their work, and share one total.'},
  ]},
  {title: 'Language models', summary: 'Write the steps of a small language model as GPU programs.', chapters: [
    {folder: 'attention', title: 'Attention', summary: 'Let each word look at the other words, and turn scores into probabilities.'},
    {folder: 'keep-and-reuse', title: 'The KV cache', summary: 'Save results that the next word needs again.'},
    {folder: 'again-and-again', title: 'Fewer kernel launches', summary: 'Start the same kernels for each word, and count the starts.'},
  ]},
];
