#!/usr/bin/env python3
"""Require the compiled CUDA kernel before starting the unchanged TrayVision adapter.

Only startup and health reporting are added here. All inference, thresholds and
response conversion remain in server.py and the pinned vendor tree.
"""
import http.server
import os
from pathlib import Path
import threading


def check_kernel():
    import torch
    import MultiScaleDeformableAttention as kernel

    if not torch.cuda.is_available():
        raise RuntimeError('TrayVision requires CUDA; refusing CPU fallback')
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError('This CoLSR kernel image was built for H100 (sm_90)')
    # Launch the actual CUDA extension: importing alone does not prove usable GPU code.
    value = torch.ones((1, 1, 1, 1), device='cuda')
    shapes = torch.tensor([[1, 1]], device='cuda', dtype=torch.long)
    starts = torch.tensor([0], device='cuda', dtype=torch.long)
    locations = torch.full((1, 1, 1, 1, 1, 2), .5, device='cuda')
    weights = torch.ones((1, 1, 1, 1, 1), device='cuda')
    result = kernel.ms_deform_attn_forward(value, shapes, starts, locations, weights, 1)
    torch.cuda.synchronize()
    if not torch.equal(result, torch.ones_like(result)):
        raise RuntimeError(f'CoLSR CUDA startup self-test failed: {result}')
    return dict(loaded=True, path=kernel.__file__, cuda_test=True, arch='sm_90')


def hinge_kernel_loaded():
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            if b'hinge_server.py' in (proc / 'cmdline').read_bytes():
                if 'MultiScaleDeformableAttention' in (proc / 'maps').read_text():
                    return True
        except (OSError, PermissionError):
            continue
    return False


def main():
    # Exceptions intentionally terminate startup with a traceback and nonzero status.
    kernel = check_kernel()
    print(f'CoLSR CUDA kernel required and verified: {kernel}', flush=True)
    import server

    class Handler(server.Handler):
        def send(self, code, obj, retry_after=None):
            if self.path == '/health' and code == 200:
                obj = dict(obj, colsr_kernel=dict(kernel, hinge_loaded=hinge_kernel_loaded()))
            super().send(code, obj, retry_after)

    server.start_loop()
    threading.Thread(target=server.warmup, daemon=True).start()
    threading.Thread(target=server.watchdog, daemon=True).start()
    http.server.ThreadingHTTPServer((server.BIND, server.PORT), Handler).serve_forever()


if __name__ == '__main__':
    main()
