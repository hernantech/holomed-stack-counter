#!/usr/bin/env python3
"""Stage the Thor's two verified venvs as the docker build context "venvs", without copying data or changing the originals.

`cp -al` makes a hard-linked mirror (no bytes copied). Then each venv_hf file whose bytes equal venv_app's file at the same
relative path is relinked, in the mirror only, to venv_app's inode. Both venvs go into the image in ONE layer, so the shared
torch + CUDA wheels are stored once. Only directory entries inside the stage change; the original venvs are never written.
Usage (on the Thor): python3 stage_venvs.py [src=~/holomed] [stage=~/holomed/build/tvbox-venvs]"""
import filecmp, os, shutil, subprocess, sys

src = os.path.realpath(os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else '~/holomed'))
stage = os.path.realpath(os.path.expanduser(sys.argv[2] if len(sys.argv) > 2 else '~/holomed/build/tvbox-venvs'))
VENVS = ('venv_app', 'venv_hf')
assert all(not stage.startswith(os.path.join(src, v)) for v in VENVS) and stage != src, 'stage must not be a source venv'
if os.path.exists(stage):
    shutil.rmtree(stage)   # unlinks the mirror's entries only; the source venvs keep their own links
os.makedirs(stage)
for v in VENVS:
    subprocess.check_call(['cp', '-al', os.path.join(src, v), os.path.join(stage, v)])
a, b = (os.path.join(stage, v) for v in VENVS)
n = saved = 0
for root, _, files in os.walk(b):
    for f in files:
        pb = os.path.join(root, f); pa = os.path.join(a, os.path.relpath(pb, b))
        if os.path.islink(pb) or os.path.islink(pa) or not os.path.isfile(pa):
            continue
        sa, sb = os.stat(pa), os.stat(pb)
        if sa.st_ino == sb.st_ino or sa.st_size != sb.st_size or sa.st_mode != sb.st_mode or not filecmp.cmp(pa, pb, shallow=False):
            continue
        tmp = pb + '.tvbox-link'; os.link(pa, tmp); os.replace(tmp, pb); n += 1; saved += sb.st_size
print(f'staged {stage}: {n} identical venv_hf files share venv_app inodes ({saved / 1e9:.2f} GB stored once)')
