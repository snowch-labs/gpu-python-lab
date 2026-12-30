# SPDX-License-Identifier: MIT
"""The two checks around a deploy of main. .github/workflows/deploy.yml runs them.

They follow C Foundry's deploy.py. Merging a pull request is the approval, and
reverting it is the way back. README.md says how to take the course offline.

  deploy.py gate   only main's head, protected, with its checks passed, and with
                   the shared project's files from a revision on that project's main
  deploy.py live   Pages serves exactly the files of out/site
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

REPO = 'snowch-labs/gpu-python-lab'
SHARED = 'snowch-labs/course-and-lab-shared'
ROOT = 'https://snowch-labs.github.io/gpu-python-lab/'
SITE = Path('out/site')
# The jobs of the verify workflow that must have passed: the course's own checks, and shared's
# licence check (LC-27) of the site and of the offline page, which a deploy started by hand must wait for too.
CHECKS = ('course', 'licence / check', 'licence-offline / check')
# Pages can serve old files for some minutes: up to about 15 minutes in all.
WAITS = (0, 15, 30, 60, 120, 240, 420)


def require(condition, message):
    if not condition:
        raise SystemExit('Stopped: ' + message)


def api(path):
    return json.loads(subprocess.run(['gh', 'api', path], check=True, capture_output=True, text=True).stdout)


def gate(env):
    commit = env.get('GITHUB_SHA')
    require(env.get('GITHUB_REPOSITORY') == REPO and env.get('GITHUB_REF') == 'refs/heads/main', 'only main of ' + REPO + ' deploys')
    require(env.get('GITHUB_REF_PROTECTED') == 'true', 'main has no ruleset yet')
    # A re-run of an old run never deploys.
    require(api(f'repos/{REPO}/git/ref/heads/main')['object']['sha'] == commit, 'this commit is no longer the head of main')
    for check in CHECKS:
        runs = [run for run in api(f'repos/{REPO}/commits/{commit}/check-runs?check_name={urllib.parse.quote(check)}&filter=latest')['check_runs']
                if run['app']['slug'] == 'github-actions']
        require(runs and all(run['conclusion'] == 'success' for run in runs), f'the {check} check has not passed for this commit')
    revision = json.loads(Path('shell.json').read_text())['revision']
    require(api(f'repos/{SHARED}/compare/main...{revision}')['status'] in ('behind', 'identical'),
            'shell.json names a revision that is not on main of ' + SHARED)
    print('This commit may be deployed')


def wrong(files):
    def one(path):
        name = path.relative_to(SITE).as_posix()
        try:
            with urllib.request.urlopen(f'{ROOT}{urllib.parse.quote(name)}?t={time.time_ns()}', timeout=60) as reply:
                body = reply.read()
        except (urllib.error.URLError, TimeoutError) as error:
            return f'{name} ({error})'
        return None if sha256(body).digest() == sha256(path.read_bytes()).digest() else name
    with ThreadPoolExecutor(6) as pool:
        return sorted(filter(None, pool.map(one, files)))


def live(env):
    files = [path for path in SITE.rglob('*') if path.is_file()]
    require(files, 'out/site is empty')
    for delay in WAITS:
        time.sleep(delay)
        differ = wrong(files)
        if not differ:
            print('Pages serves all', len(files), 'files')
            return
    require(False, 'Pages does not serve these files as built: ' + ', '.join(differ[:10]))


if __name__ == '__main__':
    actions = dict(gate=gate, live=live)
    if len(sys.argv) != 2 or sys.argv[1] not in actions:
        sys.exit(__doc__)
    actions[sys.argv[1]](os.environ)
