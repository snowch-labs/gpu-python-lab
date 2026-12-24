// SPDX-License-Identifier: MIT
// Every chapter of the course in order, by part, also the ones that are not written yet. The
// home page is made from this list. A chapter is a link when course.mjs has a chapter with the
// same folder, and then its title and summary come from there. Any other chapter needs a title
// and a summary here, and the page shows it as plain text, marked Planned. A chapter's number is
// its place in this list.
export const PLAN = [
  {title: 'How a GPU works', summary: 'Write small GPU programs, and see which part of the GPU does what.', chapters: [
    {folder: 'first-gpu-programs'},
    {folder: 'side-by-side', title: 'Threads side by side', summary: 'Let many threads count together, and see what happens when they take different ways.'},
    {folder: 'working-together', title: 'Threads that work together', summary: 'Share a small memory inside a block, and make threads wait for each other.'},
    {folder: 'finding-faults', title: 'Finding faults in a kernel', summary: 'Find a value that is missing, and tell a rounding difference from a fault.'},
    {folder: 'patterns', title: 'Patterns that programs share', summary: 'Pick values, keep some of them in order, and multiply matrices.'},
    {folder: 'inside-the-gpu', title: 'Inside the GPU', summary: 'Follow one program through every part of the GPU.'},
    {folder: 'blur', title: 'Project: blur a picture', summary: 'Blur a picture, count its brightness, and explain how the GPU does the work.'},
  ]},
  {title: 'Faster programs', summary: 'Get the same result with less work for the GPU.', chapters: [
    {folder: 'memory-requests', title: 'Fewer trips to memory', summary: 'Arrange the data so that the GPU reads it in fewer steps.'},
    {folder: 'less-work', title: 'Less work', summary: 'Use a value twice, and choose the size of a block.'},
    {folder: 'comparing', title: 'Comparing two programs fairly', summary: 'Find out what holds a kernel back, and compare two versions.'},
    {folder: 'slow-kernel', title: 'Project: a slow kernel', summary: 'Make a slow kernel do less, and show that it does.'},
  ]},
  {title: 'Two GPUs', summary: 'Split one job over two GPUs, and put the results together.', chapters: [
    {folder: 'two-gpus', title: 'Two GPUs, two memories', summary: 'Split the work, join the results, and copy from one GPU to the other.'},
    {folder: 'exchanging', title: 'Exchanging results', summary: 'Let two GPUs trade the edges of their work, and share one total.'},
    {folder: 'blur-on-two', title: 'Project: a blur on two GPUs', summary: 'Blur one picture on two GPUs, and get the same picture as on one.'},
  ]},
  {title: 'Language models', summary: 'Write the steps of a small language model as GPU programs.', chapters: [
    {folder: 'attention', title: 'Attention', summary: 'Let each word look at the other words, and turn scores into probabilities.'},
    {folder: 'keep-and-reuse', title: 'Keep and reuse', summary: 'Save results that the next word needs again.'},
    {folder: 'again-and-again', title: 'The same work for every word', summary: 'Start the same kernels for each word, and count the starts.'},
    {folder: 'next-characters', title: 'Project: the next characters', summary: 'Let a tiny model choose how a text goes on.'},
  ]},
];
