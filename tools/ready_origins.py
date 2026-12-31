#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""python3 -B tools/ready_origins.py [content/ready.json]

Lists where the code in content/ready.json comes from. It reads every function and global that
a module's LLVM IR defines, declares or names, and every function and variable of its PTX, and
sorts each by its name: the course's kernels (__main__), Numba, LLVM libc and runtime-gpu's own
helpers. LLVM's intrinsics (llvm.*) are compiler built-ins, not code. It prints how many of the
modules hold each, and fails on a name that it cannot place, so that content/NOTICE.txt and the
entry in served-files.json can be brought up to date before the file is served.
"""
import collections
import json
from pathlib import Path
import re
import sys

ORIGINS = [
    # A kernel's own functions, and its shared arrays (cuda.shared.array), which have no other name.
    ('course', re.compile(r'(?:_ZN(?:\d+NumbaEnv|6cudapy)?)?8__main__|_ready_name_\d+_$')),
    ('LLVM intrinsic', re.compile(r'llvm\.')),
    ('Numba', re.compile(r'_ZN\w*?\d+numba\d|\.numba\.|___numba_')),
    # runtime-gpu's __nv_ entry points (runtime/recipes/libm/nv_math.cpp) are each a call into an
    # LLVM libc function, so a module with one holds both.
    ('runtime-gpu', re.compile(r'warp_shuffle$|__nv_')),
    ('LLVM libc', re.compile(r'__lab_libm_|__nv_')),
]


def names(ir, ptx):
    found = set(re.findall(r'^(?:define|declare)\b[^@\n]*@("[^"]+"|[\w$.]+)', ir, re.M))
    found |= set(re.findall(r'^@("[^"]+"|[\w$.]+)\s*=', ir, re.M))
    found |= set(re.findall(r'\bcall\b[^@\n]*@("[^"]+"|[\w$.]+)\(', ir))
    found |= set(re.findall(r'\.(?:func|entry)\s+(?:\([^)]*\)\s*)?([\w$.]+)', ptx))
    found |= set(re.findall(r'\.(?:global|const|shared)\s[^;]*?([\w$.]+)(?:\[\d*\])?\s*(?:=|;)', ptx))
    found |= set(re.findall(r'\bcall(?:\.uni)?\s+(?:\([^)]*\),\s*)?([\w$.]+)', ptx))
    return {name.strip('"') for name in found}


def origins(name):
    labels = [label for label, pattern in ORIGINS if pattern.match(name)]
    return labels[:1] if labels[:1] == ['course'] else labels


def main(path):
    modules = json.loads(Path(path).read_text())
    held, unknown = collections.defaultdict(set), collections.defaultdict(set)
    for number, (ir, ptx) in enumerate(modules.items()):
        for name in names(ir, ptx):
            labels = origins(name)
            for label in labels:
                held[label].add(number)
            if not labels:
                unknown[name].add(number)
    others = set().union(*(held[label] for label in held if label not in ('course', 'LLVM intrinsic')))
    for label, _ in ORIGINS:
        print(f'{len(held[label]):4} modules hold {label} code' if label != 'LLVM intrinsic'
              else f'{len(held[label]):4} modules call LLVM intrinsics')
    print(f'{len(others):4} of {len(modules)} modules hold code that is not the course\'s')
    for name, where in sorted(unknown.items()):
        print(f'unknown: {name} in {len(where)} modules', file=sys.stderr)
    return 1 if unknown else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else 'content/ready.json'))
