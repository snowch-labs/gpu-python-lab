# GPU Programming in Python

This is a free course in GPU programming that runs in the browser. It teaches how a GPU is
built and how to write programs for it in Python with CUDA. The GPU is simulated, so a
learner needs no GPU and installs nothing. It is for people who know Python functions,
loops and lists.

The course is being built. Part 1, six chapters with its project, the three chapters of part 2, "Fewer trips to memory", "Read once and fill the warps" and "Comparing two programs fairly", with its project, the three chapters of part 3, "Where does the time go?", "Copy while the GPU works" and "From a disk", the two chapters of part 4, "Two GPUs, two memories" and "Exchanging results between GPUs", with its project, the three chapters of part 5, "Attention", "The KV cache" and "Fewer kernel launches", with its project, and the three chapters of part 6, "Profiling a whole program", "Batches" and "Managed memory", with its project, are written. When `runtime.json` names a
release of the runtime, the course is online at
[snowch-labs.github.io/gpu-python-lab](https://snowch-labs.github.io/gpu-python-lab/).

This is an independent project. NVIDIA did not make, sponsor or endorse it. NVIDIA, CUDA,
GPUDirect, RAPIDS and Nsight are trademarks or registered trademarks of NVIDIA Corporation or its
affiliates in the U.S. and other countries. Other names of NVIDIA software, such as cuFile, KvikIO and NCCL, may be
trademarks of NVIDIA too. The names are used here only to say what the course teaches and which
programs run.

This course is for learning. It may have mistakes, and it comes with no warranty: see the MIT
licence. Check NVIDIA's documentation before you rely on anything it says about NVIDIA's products.

## Work on the course

You need Node.js 22 and Python 3. There is nothing to install.

```sh
node --test tests/*.test.mjs
node serve.mjs
```

The first command checks the lessons. The second builds the site and serves it on your own
computer. It prints the address. `content/README.md` is the guide for authors.

## The runtime

Programs run in a release of [runtime-gpu](https://github.com/snowch-labs/runtime-gpu). Its
files are never kept here. `runtime.json` names the release, and that is called the pin.
Without a pin the course is offline, and one small page says so.

To pin a release, open a pull request with three files. `runtime.json` holds:

```json
{
  "runtimes": [
    {
      "repository": "snowch-labs/runtime-gpu",
      "tag": "the tag of the release",
      "commit": "the commit of the tag",
      "inventory_sha256": "the SHA-256 of inventory.json, from the release page",
      "runtime_url": "https://snowch-labs.github.io/runtime-gpu/the version/"
    }
  ]
}
```

These commands check the release and write `runtime-block.html`, the list of its source
files that every page shows:

```sh
python3 -B runtime_pin.py release .work/runtime
python3 -B runtime_pin.py fill .work/runtime
```

The third file is `content/ready.json`: see the next part. Merging that pull request puts
the course on GitHub Pages. The deploy stops if `main` has no ruleset. After adding one,
start the workflow "Deploy the course" on `main` by hand.

To try the lessons with a release that was built but not published, name the output folder
of runtime-gpu's release tool:

```sh
node serve.mjs --release FOLDER
GPU_RELEASE=FOLDER node --test tests/*.test.mjs
```

## The compiled kernels

`content/ready.json` holds the kernels of the course, compiled by the runtime. With it a
learner sees the first result before the compiler has loaded, which is another 10 MB. The
runtime compiles any kernel that is not in the file, so an old file makes a lesson slower
but not wrong. Make the file again after each change of a kernel and for each version of the
runtime. This needs Playwright, found through `NODE_PATH`:

```sh
node serve.mjs --release FOLDER
node tools/ready.mjs http://127.0.0.1:8000/gpu-python-lab/
```

Use the address that the first command prints.

Then run `python3 -B tools/ready_origins.py`. It lists which modules hold code of Numba, LLVM libc
and runtime-gpu, and fails on a function or global that it cannot place. Say what it finds in
`content/NOTICE.txt` and in the file's entry in `served-files.json`. Put the file's new SHA-256
(`sha256sum content/ready.json`) in its entry in `served-files.json`. The licence check fails
until the entry names the bytes that were checked.

## One window for all lessons

The simulated GPU takes some seconds to start, so it stays when the learner goes to another
lesson. `src/app.mjs` does that: a link to another page of the course puts the content of
that page in the same window. Every page also works by itself.

## The shared header

This command takes the shared files from another revision of the shared project. It stops if
they need a file that the course does not take yet.

```sh
node shell.mjs import REVISION
```

A deploy stops while `shell.json` names a revision that is not on that project's main.

`tests/browser.cjs` tests the pages in Chromium with Playwright, and `tests/offline.cjs` tests the course
after it was saved and the server is gone. Their first lines say how.

Each page names its styles and scripts with the version of all of them (`?v=`), so that a browser
never shows a new page with old styles. `course-files.json` lists every file for the saved copy.
`node build.mjs` writes both.

| Folder or file | What it holds |
| --- | --- |
| `content/` | The lessons, as data, the plan of all chapters, and the compiled kernels |
| `content/manuals.mjs` | The calls that the Manuals button explains, each with an example and its page in the official manual |
| `layout.mjs`, `build.mjs` | Turn the lessons into pages |
| `src/app.mjs` | Starts every page, and changes the page in the same window. After an update of the course it loads the next page in full |
| `src/lesson.mjs`, `src/steps.mjs` | The guess, the program, the check and the learner's work, shown as four steps |
| `src/project.mjs` | The project at the end of a part: one program in steps, each with its check, hints and outline |
| `src/map.mjs`, `src/picture.mjs` | The drawing of the CPU and the GPU, and pictures made of numbers |
| `content/memory.mjs` | The pictures in step 3 of part 2: one warp and the pieces of memory it asks for, and the warps of a launch |
| `src/counts.mjs` | What the simulated GPU counted for each line, shown below Output in part 2 |
| `content/openings.mjs` | Still pictures at the top of lessons |
| `content/cycles.mjs`, `src/cycles.mjs` | The pictures of cycles in the model GPU: what a warp waits for, warps that take turns, blocks on their SMs, and the caches. In step 3 and below Output |
| `src/check.mjs`, `src/answer.mjs` | Whether a mended program is right, the answer after three wrong tries, and errors in one line |
| `src/machine.mjs` | The link to the shared code runner and the runtime |
| `src/shell/`, `shell.json`, `shell.mjs` | The header, Settings, the code runner and the looks from the [shared project](https://github.com/snowch-labs/course-and-lab-shared), unchanged, the revision they are from, and the command that takes them from another revision |
| `src/header.mjs`, `src/kept.mjs`, `src/save-words.mjs` | Put the shared header and Settings on every page. Settings saves the course for use without a connection, and writes the learner's work to a file and reads it back |
| `src/gpu.css` | The looks of the parts that only this course has. A check on every pull request keeps the rest shared |
| `runtime_pin.py`, `deploy.py` | The checks of the pinned release, and of a deploy |
| `served-files.json` | Every file of the built site, with its licence and where it comes from. Shared's licence check reads it |
| `served-files-offline.json` | The same for the page that stands in for the course while it is offline |
| `CONFORMANCE.json` | The course's answers to the shared project's rules, at the shared revision it names |

## Take the course offline

If it has to go at once, for example because of a licence concern:

1. Open the [Pages settings](https://github.com/snowch-labs/gpu-python-lab/settings/pages).
2. Next to "Your site is live at", open the menu with three dots and choose Unpublish site.
3. Open the workflow ["Deploy the course"](https://github.com/snowch-labs/gpu-python-lab/actions/workflows/deploy.yml).
   In its menu with three dots choose Disable workflow. Then no merge puts the course back.

People then see GitHub's own page for a site that is not there. To put the course back,
enable the workflow and start it on `main` by hand.

A pull request can do it too. It takes longer, and one small page then says that the course
is not online now:

- **For the first release:** choose Revert on the pull request that pinned it, and merge the
  new pull request.
- **For a later release:** Revert goes back to the release before, and the course stays
  online with that one. To go offline, [edit `runtime.json`](https://github.com/snowch-labs/gpu-python-lab/edit/main/runtime.json)
  so that it holds only `{"runtimes": []}`, and merge that. To put the course back, revert it.

A learner who saved the course has a copy on their own device. With a connection the browser asks the
site first, so that learner sees too that the course is gone. Without a connection the saved copy
still opens, until the learner removes it. Nobody can remove it from here.

All of this takes only the course offline. The runtime has a site of its own, and that stays
up. If the concern is about the runtime,
[take that version down](https://github.com/snowch-labs/runtime-gpu/blob/main/tools/release/README.md#take-a-version-down) too.

## Licence

The course is under the [MIT licence](LICENSE).

Every pull request and every push to `main` runs the shared project's
[licence check](https://github.com/snowch-labs/course-and-lab-shared/blob/main/platform/licence-check/README.md)
on the built site and on the offline page, and a deploy waits for both. A file that the site serves must be in
`served-files.json`, and a file of the offline page in `served-files-offline.json`.

The compiled kernels in `content/ready.json` hold small parts of Numba, LLVM libc and runtime-gpu,
which the compiler puts in. `content/NOTICE.txt` names them and carries their licences, and every page
links it.

Report a licence concern through the
[shared compliance and remediation policy](https://github.com/snowch-labs/course-and-lab-shared/blob/main/docs/licence-compliance-and-remediation.md#report-a-concern).
