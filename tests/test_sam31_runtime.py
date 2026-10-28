"""Fast SAM3.1 adapter contracts; model construction is the only external fake."""
import contextlib
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'mac'))
import modelzoo
from offload.inference import InferenceEngine


class RegistryTests(unittest.TestCase):
    def test_cloud_only_optional_entry_never_changes_local_default(self):
        with tempfile.TemporaryDirectory() as folder:
            missing = os.path.join(folder, 'registry.json')
            local, _ = modelzoo.load_registry(missing)
            self.assertEqual(local[0]['id'], 'seg7_432')
            self.assertNotIn('sam31', [row['id'] for row in local])
            cloud, _ = modelzoo.load_registry(missing, cloud=True)
            sam = next(row for row in cloud if row['id'] == 'sam31')
            self.assertFalse(sam['enabled'])
            self.assertIn('file missing', sam['reason'])
            with patch.object(modelzoo.os.path, 'isfile', return_value=True), \
                 patch.object(modelzoo.importlib.util, 'find_spec', return_value=object()):
                cloud, _ = modelzoo.load_registry(missing, cloud=True)
            sam = next(row for row in cloud if row['id'] == 'sam31')
            self.assertTrue(sam['enabled'])
            self.assertEqual(sam['group'], ['instrument'])
            with patch.object(modelzoo.os.path, 'isfile', return_value=True), \
                 patch.object(modelzoo.importlib.util, 'find_spec', return_value=None):
                cloud, _ = modelzoo.load_registry(missing, cloud=True)
            sam = next(row for row in cloud if row['id'] == 'sam31')
            self.assertFalse(sam['enabled'])
            self.assertIn('dependency', sam['reason'])

    def test_registry_cannot_enable_sam31_locally(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'registry.json'
            path.write_text(json.dumps([dict(id='sam31', kind='sam31', path='model.pt', res=1008)]))
            with patch.object(modelzoo.os.path, 'isfile', return_value=True):
                entries, problem = modelzoo.load_registry(str(path))
            self.assertIsNone(problem)
            sam = next(row for row in entries if row['id'] == 'sam31')
            self.assertFalse(sam['enabled'])
            self.assertIn('cloud', sam['reason'])


class Sam31Tests(unittest.TestCase):
    def setUp(self):
        self.module = importlib.import_module('sam31_masker')

    def test_bad_checkpoint_rejected_before_model_construction(self):
        with tempfile.NamedTemporaryFile() as checkpoint:
            checkpoint.write(b'corrupted checkpoint'); checkpoint.flush()
            with patch.object(torch.cuda, 'is_available', return_value=True):
                with self.assertRaisesRegex(ValueError, 'SHA256'):
                    self.module.Sam31Masker(checkpoint.name)

    def test_cpu_rejected_explicitly(self):
        with patch.object(torch.cuda, 'is_available', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'CUDA'):
                self.module.Sam31Masker('/missing.pt')

    def test_frame_prompt_masks_and_precision_are_isolated(self):
        images, states, prompts, builds, output_sizes = [], [], [], [], []
        detector = object()
        class Processor:
            def __init__(self, model, confidence_threshold, device):
                self.assert_detector = model is detector
                if not self.assert_detector or confidence_threshold != .5 or device != 'cuda':
                    raise AssertionError('wrong SAM processor construction')
            def set_image(self, image):
                images.append(np.array(image))
                state = dict(original_height=image.height, original_width=image.width); states.append(state)
                return state
            def set_text_prompt(self, prompt, state):
                if not torch.is_autocast_enabled('cuda'):
                    raise AssertionError('SAM inference requires scoped bf16')
                prompts.append(prompt)
                output_sizes.append((state['original_height'], state['original_width']))
                if prompt == 'empty':
                    return dict(masks=torch.empty((0, 1, 2, 3), dtype=torch.bool),
                                boxes=torch.empty((0, 4)), scores=torch.empty((0,)))
                return dict(masks=torch.tensor([[[[False, True, False], [True, True, False]]]]),
                            boxes=torch.tensor([[-1., .4, 5., 2.]]), scores=torch.tensor([.75]))
        def build(**kwargs):
            builds.append(kwargs)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            tracker_ctx = torch.autocast('cuda', dtype=torch.bfloat16)
            tracker_ctx.__enter__()  # The tracker wrapper enters before detector construction.
            ctx = torch.autocast('cuda', dtype=torch.bfloat16)
            ctx.__enter__()  # Exact upstream predictor construction side effect.
            return SimpleNamespace(model=SimpleNamespace(detector=detector,
                                   tracker=SimpleNamespace(bf16_context=tracker_ctx)), bf16_context=ctx)
        fake_modules = {
            'sam3': SimpleNamespace(),
            'sam3.model_builder': SimpleNamespace(build_sam3_predictor=build),
            'sam3.model.sam3_image_processor': SimpleNamespace(Sam3Processor=Processor),
        }
        with tempfile.NamedTemporaryFile() as checkpoint, contextlib.ExitStack() as stack:
            checkpoint.write(b'fixture'); checkpoint.flush()
            stack.enter_context(patch.object(self.module, 'CHECKPOINT_SHA256', hashlib.sha256(b'fixture').hexdigest()))
            stack.enter_context(patch.dict(sys.modules, fake_modules))
            stack.enter_context(patch.object(torch.cuda, 'is_available', return_value=True))
            stack.enter_context(patch.object(torch.cuda, 'is_bf16_supported', return_value=True))
            stack.enter_context(patch.object(torch.cuda, 'synchronize'))
            old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
            self.addCleanup(setattr, torch.backends.cuda.matmul, 'allow_tf32', old[0])
            self.addCleanup(setattr, torch.backends.cudnn, 'allow_tf32', old[1])
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
            masker = self.module.Sam31Masker(checkpoint.name)
            self.assertFalse(torch.is_autocast_enabled('cuda'))
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
            self.assertFalse(torch.backends.cudnn.allow_tf32)
            bgr = np.full((2, 3, 3), [7, 15, 31], dtype=np.uint8)
            instances, timings = masker(bgr)
            self.assertFalse(torch.is_autocast_enabled('cuda'))
            self.assertEqual((masker.backend, masker.device), ('torch', 'cuda'))
            self.assertNotIn('CUDAExecutionProvider', getattr(masker, 'providers', []))
            self.assertEqual(instances[0]['name'], 'instrument')
            self.assertEqual(instances[0]['class_id'], 0)
            self.assertEqual(instances[0]['xyxy'], [0, 0, 3, 2])
            self.assertEqual(instances[0]['score'], .75)
            np.testing.assert_array_equal(instances[0]['mask'], [[False, True, False], [True, True, False]])
            np.testing.assert_array_equal(images[0][0, 0], [31, 15, 7])
            self.assertEqual(set(timings), {'rf_pre', 'rf_infer', 'rf_post'})
            masker.set_prompt('empty')
            self.assertEqual(masker(bgr)[0], [])
            self.assertIsNot(states[0], states[1])
            self.assertEqual(prompts, ['surgical instrument', 'empty'])
            self.assertEqual(builds, [dict(checkpoint_path=checkpoint.name, version='sam3.1',
                                          use_fa3=False, async_loading_frames=False, compile=False, warm_up=False)])
            native = np.full((4, 6, 3), [51, 61, 71], dtype=np.uint8)
            masker.set_prompt('shoe')
            with self.assertRaisesRegex(RuntimeError, 'frame failure'):
                with masker.source_frame(native):
                    instances, _ = masker(bgr)
                    self.assertEqual(instances[0]['mask'].shape, (2, 3))
                    self.assertEqual(instances[0]['xyxy'], [0, 0, 3, 2])
                    self.assertEqual(images[-1].shape, (4, 6, 3))
                    np.testing.assert_array_equal(images[-1][0, 0], [71, 61, 51])
                    self.assertEqual(output_sizes[-1], (2, 3))
                    raise RuntimeError('frame failure')
            masker(bgr)
            self.assertEqual(images[-1].shape, (2, 3, 3))
            np.testing.assert_array_equal(images[-1][0, 0], [31, 15, 7])

    def test_failed_builder_restores_tf32(self):
        def build(**kwargs):
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
            raise RuntimeError('fixture build failure')
        with tempfile.NamedTemporaryFile() as checkpoint:
            checkpoint.write(b'fixture'); checkpoint.flush()
            before = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
            with patch.object(self.module, 'CHECKPOINT_SHA256', hashlib.sha256(b'fixture').hexdigest()), \
                 patch.object(torch.cuda, 'is_available', return_value=True), \
                 patch.dict(sys.modules, {'sam3.model_builder': SimpleNamespace(build_sam3_predictor=build),
                    'sam3.model.sam3_image_processor': SimpleNamespace(Sam3Processor=object)}):
                with self.assertRaisesRegex(RuntimeError, 'fixture build failure'):
                    self.module.Sam31Masker(checkpoint.name)
            self.assertEqual((torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32), before)


class OffloadStateTests(unittest.TestCase):
    def test_prompt_state_exposes_selected_model_capability(self):
        engine = InferenceEngine(synthetic=True)
        engine.stream = {'settings': dict(mask_model='sam31', sam3_prompt='surgical forceps')}
        state = engine.state()['models']['mask']
        self.assertTrue(state['prompt_supported'])
        self.assertEqual(state['prompt'], 'surgical forceps')
        engine.stream['settings']['mask_model'] = 'seg7_432'
        self.assertFalse(engine.state()['models']['mask']['prompt_supported'])

    def test_worker_routes_torch_sam_masks_and_updates_cached_prompt(self):
        from test_offload_protocol import stream, meta
        sys.path.insert(0, str(ROOT / 'mac' / 'gui'))
        import pipeline
        entry = dict(id='sam31', kind='sam31', label='SAM fixture', path='/fixture.pt',
                     res=1008, classes=['instrument'], cls_cols=[0], tau=.5,
                     group=['instrument'], enabled=True, reason='', sha256=None,
                     deployable=True, note='')
        frames, grouped, native_frames = [], [], []
        class Masker:
            backend, device = 'torch', 'cuda'
            prompt = 'surgical instrument'
            original = None
            @contextlib.contextmanager
            def source_frame(self, bgr):
                self.original = bgr
                try: yield
                finally: self.original = None
            def set_prompt(self, value): self.prompt = value
            def __call__(self, bgr):
                frames.append((bgr.shape, self.prompt))
                if self.original is not None: native_frames.append(self.original)
                mask = np.zeros(bgr.shape[:2], np.bool_)
                mask[10:20, 10:20] = True
                return [dict(name='instrument', class_id=0, score=.8,
                             xyxy=[10, 10, 20, 20], mask=mask)], {}
        masker = Masker()
        def group(instances, classes, min_area):
            grouped.append((instances[0]['name'], classes))
            return []
        class Track: nid = 0
        def load_models(p):
            p.LF = SimpleNamespace(Track=Track)
            p.LM = SimpleNamespace(stack_components=group)
            p.mm.gate.set()
        engine = InferenceEngine(threads=1)
        config = stream()
        config['settings'].update(mask_model='sam31', sam3_prompt='forceps', counter=False)
        with patch.object(torch.cuda, 'is_available', return_value=True), \
             patch.object(modelzoo, 'load_registry', return_value=([entry], None)), \
             patch.object(modelzoo, 'build_masker', return_value=masker), \
             patch.object(pipeline.Pipeline, '_load_models', load_models):
            try:
                engine.configure(config)
                self.assertTrue(engine.ready, engine.error)
                original = np.zeros((48, 64, 3), np.uint8)
                record = engine.infer(original, meta(1))
                self.assertEqual(record['mask_model'], 'sam31')
                self.assertEqual(record['classes'], {'instrument': 1})
                self.assertEqual(record['instances'][0]['class_id'], 0)
                self.assertEqual(grouped, [('instrument', ('instrument',))])
                self.assertEqual(frames[-1], ((1080, 1920, 3), 'forceps'))
                self.assertIs(native_frames[-1], original)
                self.assertIsNone(masker.original)
                with patch.object(engine.pipeline, '_update', side_effect=RuntimeError('update failed')):
                    with self.assertRaisesRegex(RuntimeError, 'update failed'):
                        engine.infer(original, meta(2))
                self.assertIsNone(masker.original)
                old_generation = engine.pipeline.gen
                config['settings']['sam3_prompt'] = 'retractor'
                config['config_epoch'] = 1
                engine.configure(config)
                self.assertTrue(engine.ready, engine.error)
                self.assertIs(engine.pipeline.mm.masker, masker)
                self.assertEqual(masker.prompt, 'retractor')
                self.assertGreater(engine.pipeline.gen, old_generation)
                self.assertIsNone(engine.pipeline.result)
                self.assertEqual(engine.state()['models']['mask']['prompt'], 'retractor')
                masker.device = 'cpu'
                engine.configure(config)
                self.assertFalse(engine.ready)
                self.assertIn('CPU fallback is disabled', engine.error)
            finally:
                engine.close()


if __name__ == '__main__':
    unittest.main()
