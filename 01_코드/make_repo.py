r"""Build the public GitHub repo folder from the OneDrive share folder.
Left out on purpose:
 - driving videos that show real people (portrait rights): capstone r01 r02 r04 r05 r07 r08 r09, pilot video A (mA)
 - 06_보고서 (has the student ID and signature fields)
Usage: python make_repo.py <share_dir> <repo_dir>
"""
import os, re, shutil, sys

share, repo = sys.argv[1], sys.argv[2]
REAL = {'r01', 'r02', 'r04', 'r05', 'r07', 'r08', 'r09'}
skipped = []


def skip(rel):
    name = os.path.basename(rel)
    if rel.startswith('06_보고서') or name == 'README.md':
        return True
    m = (re.match(r'(r\d\d)_입력동작\.mp4$', name) or re.match(r'motion_(r\d\d)\.mp4$', name)
         or re.match(r'example_(r\d\d)', name))  # example figures include a driving frame
    if m and m.group(1) in REAL:
        return True
    if re.match(r'mA(\.mp4|_sheet\.jpg)$', name):
        return True
    return False


n = 0
for root, _, files in os.walk(share):
    for f in files:
        src = os.path.join(root, f); rel = os.path.relpath(src, share)
        if skip(rel):
            skipped.append(rel); continue
        dst = os.path.join(repo, rel); os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst); n += 1
print('copied', n)
print('skipped:'); print('\n'.join('  ' + s for s in sorted(skipped)))
big = [(r, os.path.getsize(os.path.join(r0, f)) / 2**20) for r0, _, fs in os.walk(repo) for f in fs
       for r in [os.path.relpath(os.path.join(r0, f), repo)] if os.path.getsize(os.path.join(r0, f)) > 25 * 2**20]
print('files over 25MB:', big)
