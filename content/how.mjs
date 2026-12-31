// SPDX-License-Identifier: MIT
// The question of a new learner, on the home page, and the page that answers it.
export const HOW = {
  folder: 'how-it-works',
  question: 'How can I learn GPU programming without a GPU?',
  answer: 'Your browser runs a simulated GPU. A simulated GPU is a program that works out, instruction by instruction, what a GPU would do.',
  steps: [
    ['Python runs your program', 'It is real Python, with the library Numba.'],
    ['Numba prepares the kernel', 'The kernel is the function that you wrote for the GPU. Numba turns the kernel into GPU instructions. For the programs of the lessons this work is already done, so they start sooner.'],
  ],
  // What runs the instructions, as boxes from top to bottom. A list is one row. A box may hold
  // more boxes. "chapter" is the first chapter that uses the machine: until that chapter has
  // pages, the page says Planned.
  machines: {title: 'GPGPU-Sim, the simulated GPU, runs the instructions', list: [
    {name: 'One GPU', chapter: 'first-gpu-programs', boxes: [{name: 'Simulated GPU', holds: ['Cores', 'Memory']}],
      text: 'GPGPU-Sim works out each instruction for every thread. The threads share the cores and the memory of one GPU.'},
    {name: 'Two GPUs', chapter: 'two-gpus', boxes: [[{name: 'GPU 0', holds: ['Cores', 'Memory']}, {name: 'GPU 1', holds: ['Cores', 'Memory']}]], between: 'Results are copied from one GPU to the other',
      text: 'You split one job, copy results across, and join them. The two GPUs take turns, so you see what is copied, and not a gain in speed.'},
  ]},
  see: 'You see the output, and what the threads did',
  real: [
    ['Your program.', 'You write the same Python and the same kernels as for a GPU in a computer.'],
    ['The way of working.', 'The work is split into blocks and threads, and the threads share memory.'],
    ['The numbers.', 'The simulated GPU calculates each one when you run your program. Output and the pictures below it come from your run. In some lessons that measure time or cycles, the picture in step 3 still shows an earlier run of the same program.'],
  ],
  different: [
    ['Speed.', 'The simulated GPU is much slower than a real one. Where a lesson measures time, it uses a model, and says so. The model GPU, GPGPU-Sim’s timing model of a small GPU, counts cycles. The model of a machine, in the part “Getting data to the GPU”, times copies, kernels and reads from a few stated numbers. Neither gives the speed of a real GPU.'],
    ['Size.', 'It has 64 MB of memory, so the lessons use small arrays.'],
    ['Threads that do not wait.', 'A program can be right here and wrong on a real GPU, when its threads should wait for each other and do not. The lessons show where.'],
    ['Stores outside an array.', 'The simulated GPU does not notice every one, and a real GPU does not either. A lesson shows how to find such a mistake.'],
  ],
  more: [
    {title: 'What makes this possible in a browser?', text: 'WebAssembly does. It is a form of program that every modern browser can run. Python and GPGPU-Sim were written for ordinary computers, and WebAssembly brings them into your browser, so you have nothing to install. WebAssembly itself is fast. The simulation takes the time, because the simulator does many steps for one instruction of your program.',
      link: {name: 'The web page of WebAssembly', href: 'https://webassembly.org/'}},
    {title: 'What is GPGPU-Sim?', text: 'GPGPU-Sim is an open source simulator that began at the University of British Columbia. Researchers use it to study how GPUs work. This course uses a version that was changed to run in a browser. The makers of GPGPU-Sim have no part in this course.',
      link: {name: 'GPGPU-Sim on GitHub', href: 'https://github.com/gpgpu-sim/gpgpu-sim_distribution'}},
    {title: 'Will this help me with a real GPU?', text: 'Yes. You learn the same library, Numba, and the same ideas that people use on a computer with a GPU for CUDA. You practise finding what holds a program back, in the two models. Their cycles and times are not those of a real GPU, so on a real machine you measure again, with a profiler: lessons that measure say how, under “On your own machine”. The lessons have not been tried on a real GPU yet.'},
  ],
  work: 'Your programs run on your own device, and the course does not send them anywhere. Your work is kept in this browser. In Settings you can export your work to a file, and save the course to use it without a connection.',
};
