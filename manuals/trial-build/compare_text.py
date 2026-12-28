# SPDX-License-Identifier: MIT
"""Compare visible words of the article body of a trial build and the online page."""
import difflib, html, re, sys
def body(path):
    t = open(path, encoding='utf-8', errors='replace').read()
    m = re.search(r'(?s)<div[^>]*(itemprop="articleBody"|class="body"|id="pst-main-content"|role="main")[^>]*>(.*)', t)
    t = m.group(2) if m else t
    t = re.sub(r'(?is)<(script|style|footer|nav)\b.*?</\1>', ' ', t)
    t = re.sub(r'(?is)<a class="headerlink".*?</a>', ' ', t)
    t = html.unescape(re.sub(r'<[^>]+>', ' ', t))
    return re.findall(r'\w+', t)
a, b = body(sys.argv[1]), body(sys.argv[2])
sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
print(f'{sys.argv[1].split("/")[-1]}: trial {len(a)} words, online {len(b)} words, ratio {sm.ratio():.3f}')
for op, i1, i2, j1, j2 in sm.get_opcodes():
    if op != 'equal' and (i2 - i1 + j2 - j1) > 0:
        print(f'  {op}: trial[{" ".join(a[i1:i2])[:100]}] online[{" ".join(b[j1:j2])[:100]}]')
