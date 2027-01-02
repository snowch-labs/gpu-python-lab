# Write a lesson

The shared project's [course guide](https://github.com/snowch-labs/course-and-lab-shared/tree/main/docs)
holds the rules for every course. This page says how a lesson of this course is made.

`course.mjs` lists the chapters and their lessons in order. `plan.mjs` lists every chapter,
also those not written yet. Numbers come from the order, so a file or folder has no number
in its name. The learner's saved work is kept under those names: do not change them once a
lesson is online.

A lesson is one file with these parts. Texts are HTML with only `p`, `ul`, `ol`, `li`,
`strong`, `em`, `code`, `h3` and `a`. An `intro` may also hold one still picture. The tests check that, and the length of sentences.

| Part | What it is |
| --- | --- |
| `id`, `title`, `objective` | The folder of the page, its title, and one line for the chapter's page |
| `topics` | Optional: the usual names of what the lesson teaches, such as `KV cache`. A learner who looks for one finds it under the chapter on the home page, and on the page from A to Z. The lesson explains each name, after the guess. A name stands in one lesson only |
| `intro` | What the learner needs before the question, and no more. It holds a small still picture when the question uses parts that the learner cannot see in the code. The picture does not give the answer away |
| `program` | The example. A line has at most 35 characters, so that a phone shows it whole |
| `look` | The lines that the learner needs for the question, as `[from, to]`. They are marked until the first run |
| `question`, `choices`, `right`, `why` | The guess. `why` has a text for each choice, and one under `''` for a learner who made no guess |
| `mapIntro`, `map`, `places` | The picture in step 3. Each place names the lines, what the picture shows and marks, and what happened there. `src/map.mjs` says what a place can hold |
| `after` | The reason, now that the learner has seen it happen. It shows after the last place, so a place explains each word that it uses. It opens with a question as an `h3`, and ends with one sentence to remember. A lesson that measures time or cycles has more `h3` steps: see "The shape of a lesson that measures" |
| `tryIt` | One change to the example that is worth seeing |
| `fix` | The program to mend: `goal`, `program`, `wanted`, `hints` from the first wrong try on, `solution` as changes `[from, to]`, and `pass`, the reason why it works |
| `fix.again` | The same program with other numbers. The page runs it too, so that a program that only prints the wanted text does not pass |
| `fix.lines` | Optional: how many of the last lines of Output count. A learner may print more above them |
| `fix.refuse` | Optional: a function that gives the reason why a program with the right output is still wrong |
| `counts` | Optional: the counts below Output. `cards` are pictures of chosen lines, each with `say`, true for the example only; `columns` are the columns of the table, only those the lesson explains; `shows` is the big number on each card, which the browser tests check. `src/counts.mjs` says what else it can hold |
| `cycles` | Optional: the page runs the example in the timing model, and shows its cycles below Output. `cards` are pictures of chosen launches: `share`, where the cycles of the first warp went; `turns`, warps that share a scheduler; `blocks`, which SM ran each block and when; `bars`, the cycles of some launches side by side. With `kernel: true` in place of a title, a card has the name of the kernel that the launch started. `shows` has a pattern for the total on each card, because a run can take a few cycles more or fewer |
| `timeline` | Optional: the page runs the example with the modelled timeline of the runtime, and shows it below Output. `cards` are pictures: `rows`, the timeline as rows of bars; `vary`, the total for each value of one number; `waited`, why the SMs waited; `copies`, the copies by direction. `shows` holds the total on each card, which the browser tests check. `src/timeline.mjs` says more |
| `fix.timeline` | Optional: the same for the program to mend. With `most` the run must take less time than that, in µs of the model. A program that changes the model's numbers is refused. `refuse` says what the goal keeps, counted in the run's operations, with `keep` of `content/timeline.mjs` |
| `fix.cycles` | Optional: the same for the program to mend. With `most` the launches must take fewer cycles than that. Its `hints` are for a program whose output is right: a list, or a function that gets the launches. `judge` gets the launches and the program, and gives the reason why a comparison is not fair, or an empty text. `refuse` gives the reason why a program that is fast enough is still wrong: `content/shared-places.mjs` finds a missing barrier and a shared array of the wrong size |
| `done` | What the learner can do now |

A program that calls `cuda.select_device` runs with two simulated GPUs, each with a memory of its own
(`modeOf` in `src/machine.mjs`). Every other program sees one GPU. In a lesson about two GPUs, `map` has
`gpus: 2`, and step 3 draws the CPU and both GPUs: `content/gpus.mjs` says what a place can hold. The
simulated GPUs run one after the other, and a copy between them has no real time. Such a lesson says so,
and counts copies and values in place of time.

Before the page runs a program of a lesson, a chapter task or a project, it looks for one mistake that can stop the simulated GPU: each thread stores in the place
of its own number in a shared array, and a block has more threads than places (`outsideShared` in `content/shared-places.mjs`).
Then it says so and runs nothing. It stays silent when the program does not show this without doubt.

`map.live` makes step 3 draw the learner's own run of the program as given, as CDG-203 asks: recorded
output is not lesson content. `map.timeline(place, run)` gets that run: its Output, total, bars, `vary` and
`compare` (`runOf` in `content/timeline.mjs`). Before a run, without a runtime and on paper, step 3 shows
each place's `say` and the line "Run the program in step 2, as given, to draw this picture from your run." Without a runtime the line is `NO_RUNTIME` in `src/map.mjs`. So `say`
holds only words and the model's declared numbers, written as reasoning ("100 copies pay 100 times
10 µs"). A place's `ran(run)` adds what the run measured, and its `until` is a function of the run. A
comparison is `map.compare.name = {change: [[old, new]], about}`, a changed copy of the example: the page
runs it once after the learner's run, says so first, and a place with `data: 'name'` draws it.

`map.layers` draws step 3 as a KV cache, a table for each layer: `content/layers.mjs` says what a place can hold.

`map.cycles` draws step 3 with a picture of `content/cycles.mjs`. The numbers there are written down from a run of
the model GPU. Write "about" for a number of cycles, "in this model GPU", and never a time. A time
of the modelled timeline is written "in the model", in µs or ms, and only as the model gives it.

### Three machines, never mixed

- **The simulated GPU**, GPGPU-Sim, runs each program, one block after another. It gives Output and counts.
- **The model GPU** is GPGPU-Sim's timing model of a small GPU (chapters 6 and 9, and `join-kernels`). It
  counts cycles, and runs blocks side by side.
- **The model**, or the model of a machine, is the runtime's modelled timeline (the part "Getting data to
  the GPU" and its project). It times whole copies, kernels and reads from a few stated numbers, and a
  kernel takes a fixed 20 µs. `MODEL` in `content/timeline.mjs` holds its numbers.

### The shape of a lesson that measures

A lesson that measures time in the model gives its `after` these `h3` steps, in this order: a
question about where the time goes ("Where does the time go?", or a question of its own); "What
removes it"; and last "On your own machine (optional)", one or two true sentences on how to see the
same on a real machine, with a link to the tool's documentation. It names no real speed. A lesson
that counts cycles in the model GPU has the first and the last of these, because what removes the
wait is the subject of the lessons after it. `count-starts` counts launches, not time, and has
neither of those two steps. Other lessons open `after` with their question and end with the sentence
to remember.

### Words

Use one name for one thing: "the GPU’s memory" (not "main memory" or "big memory"); a counted
"launch" ("start" is the verb); "mean" (not "average"). SMs, threads, warps, blocks and GPUs are
numbered from 0. A picture labels its boxes in short: "GPU memory", "CPU memory". A new term is in bold once, in the lesson whose `topics` holds it. Name another
chapter by its title in curly quotes, never by its number. A chapter task ends with
`This was the last page of the chapter “Title”.` The timing model is slow: keep a launch
under about 10,000 cycles and 8,192 threads, so that a phone shows it in a few seconds.

`content/manuals.mjs` holds the calls of Numba and NumPy that the Manuals button shows. A call that a lesson uses
for the first time needs an entry there, and a test stops the change without one. The programs
of the lessons decide in which lessons a call shows. Each entry has a whole program, `trial`,
and its output, `shows`. The browser tests run it.
An entry for a Numba object has `inHelp`, what a learner types in `help()`, such as `cuda.jit`, and
`object` when its full name is not `numba.` and that. For a method of the learner's own object,
`helpAs` is a call that makes such an object, then the method, such as `cuda.event().record`, so
that the hint works as typed in any program. The runtime shows the entry's `what`, `note` and
`example` first when a program calls `help()`, and Numba's own description below them. Manuals then
adds one sentence to the entry: "In your program, help(cuda.jit) shows this too." This waits for
runtime-gpu v0.1.0-rc.8: `HELP` in `content/manuals.mjs` turns both on, and a test says when.

The first hint asks a question. When a call is missing in the program to mend, the second hint
names the group of calls in Manuals, and not the call.

A chapter ends with a task: `kind: 'task'`, with `fix.explain`, a function that says what is
still wrong, from the numbers that the program printed.

## How to write a project

A project stands at the end of a part, in a row of its own on the home page. It is optional:
it does not count in the course's progress, and the next part is open without it. It is not a
chapter, so `plan.mjs` does not list it. `course.mjs` lists it in `projects`, with its `part`,
the place of the part in `plan.mjs` counted from 0. `projects/blur.mjs` is the model.

- A project is one program that the learner builds in four or five steps. Each step begins with
  the program that passed the step before, so the page shows the answer as a whole program.
- Each step has a `goal`, closed hints in `help`, an `outline`, and the checks of a task:
  `wanted`, `explain`, `again`, and where needed `race` and `refuse`. `answer` is one whole
  program that passes, and the next step's `program` is made from it. `why` is one sentence.
- A step may have `counts`, as a lesson has: then the first run of each step shows the table of
  counts below Output (no cards). `pictures: false` on the project leaves out the picture of the
  wanted output, for a project whose output is one number.
- A step may have `timeline`, as a task's `fix.timeline` has: the timeline in the model below
  Output, and with `most` a goal in time. Its `refuse` says what the step keeps, counted in the
  run's operations, so a shorter run that drops work does not pass. `projects/feed-from-disk.mjs`
  is the model.
- A step uses only what the chapters of its part and the parts before it have shown. Something
  small and new, such as `range` with two numbers, is explained in the goal.
- Break each step's answer in many small ways, and read the hint that each broken program gets.
  It must be true.

Rules of this course:

- One idea before the learner acts. The reason comes after they have seen it happen.
- The answer to a program to mend is never the example of the same lesson.
- Say what the simulated GPU shows, and never how fast a real GPU is.
- The names of NVIDIA and its products ("NVIDIA", "CUDA", "GPUDirect", "cuFile", "KvikIO",
  "RAPIDS", "Magnum IO", "Nsight", "NCCL") stand only in plain text, for what the course teaches and what
  a program works with: "what NVIDIA calls GPUDirect Storage". They are not in a name, an address,
  a file name, a title, a heading of Manuals or a picture. A new name of NVIDIA's goes into this
  list, into the notice in `layout.mjs` and the README, and into `OTHERS` in `tests/site.test.mjs`.
  No NVIDIA logo, no NVIDIA green, and no picture that imitates the look of NVIDIA's software.
- Say NVIDIA's documentation in the course's own words, and link to it. Quote it only where the
  exact words matter, and never a passage, a table or a code sample: its notice limits copying.
- Each chapter of part 3 has four steps, in this order. **Think:** the learner draws the path of the data
  and guesses the slow step, before running anything. **Measure:** run the program on the simulated GPU,
  find the step that decides the time, and change one declared number to see it move. **What removes it:**
  the technique or technology that takes that step away, said as what it removes from the path; product
  names and calls go in a short box that says when it was last checked and links to NVIDIA's documentation.
  **On your own machine:** what to look at to find the same step on a real computer (NVIDIA's profiler
  Nsight Systems, KvikIO's check of the direct path, cuFile's counters), and what the simulator does not
  show. This step is shorter than the others: what to look at and why, not a walkthrough.
- A part that shows times begins with this sentence, and every time on a card says "in this
  model": "Times in this course come from a model with numbers we chose. They are not measurements
  of any GPU, disk or NVIDIA product. Where the course follows NVIDIA's public documentation, it
  is not NVIDIA's software and may differ from it. Check NVIDIA's documentation before relying on
  any behaviour."
- After each change of a kernel, make `ready.json` again. The README of the repository says how.
