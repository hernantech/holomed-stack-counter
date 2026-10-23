"""metal.py - opt-in Apple-GPU (Metal / PyTorch MPS) path for the pool v1 counter. fp32 throughout.

Device 'metal' = the frozen CoLSR forward on the GPU, everything else as on the CPU path:
  - the model is built and loaded on the CPU exactly as for 'cpu', then only CoLSR (ex.model) moves to MPS;
  - right after the forward, every captured tensor (maps, tokens, encoder memory, Swin s4) is copied back to the CPU,
    so the post-processing (roi_align crops, PCA, top-K / per-ROI token selection) runs the CPU code unchanged;
  - the six QSet heads stay on the CPU (on MPS they give the same expectations to 1e-3 but take ~2x longer);
  - the orientation field stays on its CPU thread.

Why plain MPS read every head 0.2-0.7 low (torch 2.2.1, macOS 15, M1 Max; mac/metal_diag.py, 2026-10-23): one op.
GroundingDINO's BiMultiHeadAttention (the image<->text fusion in the 6 encoder layers) does

    attn_weights_T = attn_weights.transpose(1, 2)               # non-contiguous view
    attn_weights_l = clamp(attn_weights_T - max(...))           # elementwise: keeps the transposed strides
    attn_weights_l.masked_fill_(attention_mask_v, float('-inf'))   # IN PLACE on a non-contiguous MPS tensor

The image mask is all False (one unpadded image), so the fill should change nothing; on MPS it scrambles the tensor
(max abs error 13.6, rel 0.83, then the text-side softmax is wrong and the text tokens drift through all 6 layers).
Every other module of CoLSR matches the CPU to fp32 noise (local rel error <= 1e-5) on the same inputs.

The fix (patch_colsr_mps): on MPS, an all-False image mask is passed as None, which skips the no-op fill. This is
exact (filling nothing == not filling) and leaves the CPU path untouched. CoLSR never pads (TokExtractor asserts
it), so the mask is always all False there; a padded batch on MPS raises instead of silently drifting.
"""
import time

_PATCHED = {}


def mps_available():
    try:
        import torch
        return bool(torch.backends.mps.is_available())
    except Exception:  # noqa: BLE001
        return False


def patch_colsr_mps(model):
    """Wrap the forward of every BiMultiHeadAttention class in `model` (CoLSR's GroundingDINO fusion attention): on MPS,
    an all-False image mask becomes None. The CPU path is untouched. Idempotent per class."""
    for cls in {type(m) for m in model.modules() if type(m).__name__ == 'BiMultiHeadAttention'}:
        if getattr(cls.forward, '_metal', False):
            continue
        orig = cls.forward

        def forward(self, v, l, attention_mask_v=None, attention_mask_l=None, _orig=orig):
            if attention_mask_v is not None and v.device.type == 'mps':
                if bool(attention_mask_v.any()):
                    raise RuntimeError('metal: padded image mask on MPS would hit the in-place masked_fill bug '
                                       '(BiMultiHeadAttention); run this input on the CPU')
                attention_mask_v = None
            return _orig(self, v, l, attention_mask_v=attention_mask_v, attention_mask_l=attention_mask_l)
        forward._metal = True
        cls.forward = forward
        _PATCHED[f'{cls.__module__}.{cls.__name__}'] = True
    if not _PATCHED:
        raise RuntimeError('metal: no BiMultiHeadAttention in the model, nothing patched')


def _to_cpu(x):
    import torch
    if torch.is_tensor(x):
        return x.cpu()
    if isinstance(x, (list, tuple)):
        return type(x)(_to_cpu(v) for v in x)
    if isinstance(x, dict):
        return {k: _to_cpu(v) for k, v in x.items()}
    return x


def to_gpu(lc, heads_device='cpu'):
    """Move a CPU-built LiveCounter's CoLSR forward to MPS (in place). Post-processing stays on the CPU; heads go to
    heads_device ('cpu' default, 'mps' to compare). -> lc."""
    import torch
    if not mps_available():
        raise RuntimeError('metal: torch.backends.mps is not available on this machine')
    ex = lc.ex
    patch_colsr_mps(ex.model)
    cpu, gpu = torch.device('cpu'), torch.device('mps')
    ex.model.to(gpu)
    orig = ex.forward

    def forward(t):
        ex.device = gpu                    # TokExtractor.forward moves the input to ex.device
        try:
            maps, tok, T = orig(t)
            torch.mps.synchronize()
        finally:
            ex.device = cpu                # LiveCounter.colsr's post-processing tensors (rois, PCA) are on the CPU
        ex.cap = {k: _to_cpu(v) for k, v in ex.cap.items()}
        return _to_cpu(maps), _to_cpu(tok), T
    ex.forward = forward
    if heads_device != 'cpu':
        for _, R in lc.heads:
            R['head'].to(heads_device)
    lc.dev = heads_device
    lc.load_report.update(device='metal', colsr_device='mps', heads_device=heads_device, torch=torch.__version__)
    return lc


def warm_up(lc, n=1):
    """First MPS calls compile kernels (~10-30 s at 1080p). Run n counts on a synthetic frame + mask. -> seconds."""
    import numpy as np
    t0 = time.perf_counter()
    rng = np.random.default_rng(0)
    bgr = rng.integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
    m = np.zeros((1080, 1920), np.uint8)
    m[400:700, 800:1100] = 1
    for _ in range(n):
        lc.count(bgr, [m])
    return time.perf_counter() - t0
