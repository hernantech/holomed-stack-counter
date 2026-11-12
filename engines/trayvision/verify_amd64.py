#!/usr/bin/env python3
"""Run inside the H100 engine image: test fail-closed startup and kernel numerics."""
import importlib.abc
import importlib.util
import os
import sys
import time

import torch
import startup_amd64


class MissingKernel(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'MultiScaleDeformableAttention':
            raise ModuleNotFoundError('intentional missing-kernel startup test')


blocker = MissingKernel()
sys.modules.pop('MultiScaleDeformableAttention', None)
sys.meta_path.insert(0, blocker)
try:
    startup_amd64.check_kernel()
except ModuleNotFoundError:
    print('PASS missing kernel fails startup')
else:
    raise AssertionError('Startup accepted a missing kernel')
finally:
    sys.meta_path.remove(blocker)

print('startup', startup_amd64.check_kernel())
import MultiScaleDeformableAttention as kernel
path = os.environ['TV_COLSR_APP'] + '/colsr/CoLSR/models/GroundingDINO/ms_deform_attn.py'
spec = importlib.util.spec_from_file_location('msda', path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
shapes = torch.tensor([[100, 76], [50, 38], [25, 19], [13, 10]], device='cuda')
starts = torch.cat([shapes.new_zeros(1), (shapes[:, 0] * shapes[:, 1]).cumsum(0)[:-1]])
s = int((shapes[:, 0] * shapes[:, 1]).sum())
value = torch.randn(1, s, 8, 32, device='cuda')
loc = torch.rand(1, s, 8, 4, 4, 2, device='cuda')
weights = torch.rand(1, s, 8, 4, 4, device='cuda')
weights /= weights.sum((-1, -2), keepdim=True)
fast = lambda: kernel.ms_deform_attn_forward(value, shapes, starts, loc, weights, 64)
slow = lambda: m.multi_scale_deformable_attn_pytorch(value, shapes, loc, weights)
error = (fast() - slow()).abs().max().item()
assert error < 1e-4, error
for name, fn in [('kernel', fast), ('reference', slow)]:
    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    print(name, 'ms', 1000 * (time.perf_counter() - start) / 5)
print('PASS kernel-reference max error', error)
print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'GPU', torch.cuda.get_device_name())
