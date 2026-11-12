#!/usr/bin/env python3
"""Import the vendored modules the way each engine subprocess does; exit 1 on the first ImportError.

    verify_imports.py main    # run with TV_PY_MAIN (venv_hf): live_loop.py and what it imports at module level
    verify_imports.py hinge   # run with TV_PY_COLSR (venv_app): the CoLSR modules hinge_server.py imports, plus the CUDA kernel

A restart loop from a missing system package (pandas on the first amd64 build) is caught here, at image build time.
"""
import importlib
import os
import sys

E = os.environ.get('TV_ENGINE_DIR', os.path.dirname(os.path.abspath(__file__)))
APP = os.environ.get('TV_COLSR_APP', '/opt/holomed/app')
MODULES = {
    'main': ([E + '/vendor/eval/heads'],
             ['numpy', 'pandas', 'cv2', 'torch', 'torchvision', 'ultralytics', 'transformers', 'timm',
              'orientation_equations', 'live_loop']),
    'hinge': ([APP + '/colsr/CoLSR', APP + '/mac'],
              ['numpy', 'torch', 'PIL', 'transformers', 'MultiScaleDeformableAttention', 'main', 'datasets.transforms',
               'util.misc', 'util.slconfig', 'groundingdino.util.utils']),
}
which = sys.argv[1] if len(sys.argv) > 1 else ''
if which not in MODULES:
    sys.exit(__doc__)
paths, names = MODULES[which]
for p in reversed(paths):
    sys.path.insert(0, p)
if which == 'hinge':
    os.chdir(paths[0])   # hinge_server.py chdirs into the CoLSR repo before importing
failed = []
for name in names:
    try:
        mod = importlib.import_module(name)
        print('ok  ', name, getattr(mod, '__version__', ''), getattr(mod, '__file__', '') or '', flush=True)
    except Exception as e:  # noqa: BLE001 - report every failure, not only the first
        failed.append(name)
        print('FAIL', name, type(e).__name__, e, flush=True)
print(sys.executable, 'numpy from', sys.modules['numpy'].__file__ if 'numpy' in sys.modules else '?')
sys.exit(1 if failed else 0)
