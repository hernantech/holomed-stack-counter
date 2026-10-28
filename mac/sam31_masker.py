"""CUDA SAM3.1 detector adapter for independent, text-prompted frames.

The official 3.1 checkpoint is a multiplex detector + tracker checkpoint, not
an image-model checkpoint. Build that predictor, retain its detector, and use
Sam3Processor without ever creating a video session or propagating tracks.
"""
import contextlib
import hashlib
import time

import numpy as np

CHECKPOINT = '/data/sam3_1/sam3.1_multiplex.pt'
CHECKPOINT_SHA256 = '0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6'
DEFAULT_PROMPT = 'surgical instrument'


class Sam31Masker:
    backend = 'torch'
    device = 'cuda'

    def __init__(self, path, conf=0.5, prompt=DEFAULT_PROMPT):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('SAM3.1 requires PyTorch CUDA; CPU fallback is disabled')
        digest = hashlib.sha256()
        with open(path, 'rb') as checkpoint:
            for chunk in iter(lambda: checkpoint.read(1 << 22), b''):
                digest.update(chunk)
        if digest.hexdigest() != CHECKPOINT_SHA256:
            raise ValueError('SAM3.1 checkpoint SHA256 mismatch: ' + path)
        self.checkpoint_sha256 = digest.hexdigest()
        self.set_prompt(prompt)
        self._source_bgr = None
        # Both the module import and predictor constructor enable TF32 globally.
        # Restore these flags even if importing/loading the optional model fails.
        tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        try:
            from sam3.model_builder import build_sam3_predictor
            from sam3.model.sam3_image_processor import Sam3Processor
            predictor = build_sam3_predictor(
                checkpoint_path=path, version='sam3.1', use_fa3=False,
                async_loading_frames=False, compile=False, warm_up=False)
            # Both the tracker wrapper and the outer predictor enter persistent
            # autocast contexts (in that order). Exit BOTH in reverse order on
            # this construction thread before inference, including warm-up.
            # Leaving the tracker context open keeps PyTorch's autocast cache
            # alive across calls and leaks BF16 into other models on this thread.
            try:
                predictor.bf16_context.__exit__(None, None, None)
            finally:
                predictor.model.tracker.bf16_context.__exit__(None, None, None)
            self.processor = Sam3Processor(predictor.model.detector, device='cuda',
                                           confidence_threshold=float(conf))
            # Only the detector is retained. No tracker/video state is used.
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32

    def set_prompt(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt.strip()) > 256:
            raise ValueError('SAM3.1 prompt must contain 1 to 256 characters')
        self.prompt = prompt.strip()

    @contextlib.contextmanager
    def source_frame(self, bgr):
        """Use decoded source pixels for one serialized pipeline update.

        The call's BGR dimensions still define the output mask/box grid, so the
        counter and labels retain their 1080p contract. Always release the source
        reference, including when inference fails.
        """
        previous, self._source_bgr = self._source_bgr, bgr
        try:
            yield
        finally:
            self._source_bgr = previous

    def __call__(self, bgr):
        import torch
        from PIL import Image
        t0 = time.perf_counter()
        source = self._source_bgr if self._source_bgr is not None else bgr
        image = Image.fromarray(np.ascontiguousarray(source[:, :, ::-1]))
        t1 = time.perf_counter()
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            # A fresh state on every frame prevents stale image/prompt results.
            state = self.processor.set_image(image)
            # SAM preprocesses the original decoded image at its own 1008px
            # resolution. Only its output interpolation/box scaling uses the
            # pipeline's grid; avoid resampling the image through 1080p first.
            state['original_height'], state['original_width'] = bgr.shape[:2]
            state = self.processor.set_text_prompt(prompt=self.prompt, state=state)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        masks = state['masks'].detach().cpu().numpy()
        boxes = state['boxes'].detach().float().cpu().numpy()
        scores = state['scores'].detach().float().cpu().numpy()
        height, width = bgr.shape[:2]
        instances = []
        for mask, box, score in zip(masks, boxes, scores):
            # Sam3Processor returns N x 1 x H x W binary masks and xyxy pixels
            # in the requested output grid (the worker supplies 1080p).
            xyxy = np.rint(np.clip(box, [0, 0, 0, 0], [width, height, width, height])).astype(int).tolist()
            instances.append(dict(name='instrument', class_id=0, score=float(score),
                                  xyxy=xyxy, mask=mask[0].astype(bool, copy=False)))
        return instances, dict(rf_pre=t1 - t0, rf_infer=t2 - t1, rf_post=time.perf_counter() - t2)
