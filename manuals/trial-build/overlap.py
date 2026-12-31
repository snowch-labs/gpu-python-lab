# SPDX-License-Identifier: MIT
"""Find runs of >= N consecutive words shared by a candidate page and reference texts.
Usage: overlap.py N candidate.html ref1.html ref2.html ...  Prints the runs (candidate side only)."""
import html, re, sys
def words(path):
    t = open(path, encoding='utf-8', errors='replace').read()
    t = re.sub(r'(?is)<(script|style)\b.*?</\1>', ' ', t)
    t = html.unescape(re.sub(r'<[^>]+>', ' ', t)).lower()
    return re.findall(r"[a-z0-9]+", t.replace('__', ' '))
N = int(sys.argv[1]); K = 6
cand = words(sys.argv[2])
for ref in sys.argv[3:]:
    r = words(ref)
    sh = {tuple(r[i:i+K]) for i in range(len(r)-K+1)}
    hit = [tuple(cand[i:i+K]) in sh for i in range(len(cand)-K+1)]
    i = 0
    while i < len(hit):
        if hit[i]:
            j = i
            while j < len(hit) and hit[j]: j += 1
            n = j - i + K - 1
            if n >= N:
                print(f"{n:3d} words  [{ref.split('/')[-1]}]  {' '.join(cand[i:i+n])}")
            i = j
        else:
            i += 1
