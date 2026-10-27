"""Quick deployment checks: no Docker, CUDA imports, network or model downloads."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'deploy/cloud' / (name + '.py'))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class DeploymentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.preflight = module('preflight')

    def test_config_validates_pin_without_disclosing_token(self):
        with tempfile.TemporaryDirectory() as d:
            token = Path(d) / 'token'
            token.write_text('a' * 64 + '\n')
            token.chmod(0o600)
            result = self.preflight.check_config('100.64.0.1:8771', ':'.join(['AB'] * 32), token)
            self.assertTrue(result['ok'])
            self.assertNotIn('a' * 64, json.dumps(result))
            self.assertFalse(self.preflight.check_config('100.64.0.1:8771', 'bad', token)['ok'])
            token.chmod(0o644)
            self.assertFalse(self.preflight.check_config('100.64.0.1:8771', 'ab' * 32, token)['ok'])

    def test_missing_credentials_fail_closed(self):
        self.assertFalse(self.preflight.check_config('', '', '/no/such/token')['ok'])

    def test_health_distinguishes_link_and_models(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'status.json'
            status = dict(updated_monotonic=time.monotonic(), connected=False, ready=False)
            path.write_text(json.dumps(status))
            report = self.preflight.check_health(path)
            self.assertTrue(report['process']['alive'])
            self.assertFalse(report['link']['connected'])
            self.assertFalse(report['ok'])
            status.update(connected=True, ready=False)
            path.write_text(json.dumps(status))
            report = self.preflight.check_health(path)
            self.assertTrue(report['link']['connected'])
            self.assertFalse(report['models']['ready'])
            self.assertFalse(report['ok'])
            status['ready'] = True
            path.write_text(json.dumps(status))
            self.assertTrue(self.preflight.check_health(path)['ok'])

    def test_missing_or_stale_receipt_is_not_healthy(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'status.json'
            self.assertFalse(self.preflight.check_health(path)['ok'])
            path.write_text(json.dumps(dict(updated_monotonic=time.monotonic() - 60,
                                            connected=True, ready=True)))
            self.assertFalse(self.preflight.check_health(path)['ok'])
            path.write_text('{invalid')
            self.assertFalse(self.preflight.check_health(path)['ok'])

    def test_deliberate_pause_is_healthy_without_claiming_models_ready(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'status.json'
            path.write_text(json.dumps(dict(updated_monotonic=time.monotonic(), connected=True,
                                            ready=False, power={'state': 'paused'})))
            report = self.preflight.check_health(path)
            self.assertTrue(report['ok'])
            self.assertFalse(report['models']['ready'])

    def test_idle_worker_errors_remain_unhealthy_and_visible(self):
        failures = ({'error': 'requested CUDA counter unavailable'},
                    {'runtime': {'counter': 'failed', 'error': 'counter load failed'}},
                    {'models': {'error': 'requested mask unavailable'}})
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'status.json'
            for power in ('paused', 'off'):
                for failure in failures:
                    with self.subTest(power=power, failure=failure):
                        path.write_text(json.dumps(dict(updated_monotonic=time.monotonic(),
                                                        connected=True, ready=False,
                                                        power={'state': power}, **failure)))
                        report = self.preflight.check_health(path)
                        self.assertFalse(report['ok'])
                        self.assertTrue(report['process']['alive'])
                        self.assertTrue(report['link']['connected'])
                        self.assertFalse(report['models']['ready'])
                        self.assertIn('error', report)
                        self.assertTrue(report['error'])

    def test_default_preflight_never_imports_heavy_runtime(self):
        script = "import runpy,sys; sys.argv=['preflight']; ns=runpy.run_path('deploy/cloud/preflight.py'); assert ns['main']()==0; assert not {'torch','av','onnxruntime'} & sys.modules.keys()"
        result = subprocess.run(['python3', '-c', script], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_empty_volume_reports_models_missing_without_downloading(self):
        with tempfile.TemporaryDirectory() as d:
            report = self.preflight.check_models(d)
            self.assertFalse(report['ok'])
            self.assertEqual(list(Path(d).iterdir()), [])

    def test_extension_compatibility_changes_only_type_api(self):
        builder = module('build_colsr')
        source = 'AT_DISPATCH_FLOATING_TYPES(value.type(), "name", ([&] { value.data<float>(); }));\nAT_ASSERTM(value.type().is_cuda(), "gpu");'
        patched = builder.compatible_source(source)
        self.assertIn('value.scalar_type()', patched)
        self.assertIn('value.data_ptr<float>()', patched)
        self.assertIn('value.is_cuda()', patched)
        self.assertNotIn('value.type()', patched)

    def test_entrypoint_help_does_not_bootstrap(self):
        with tempfile.TemporaryDirectory() as d:
            fake = Path(d) / 'python'
            fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
            fake.chmod(0o755)
            result = subprocess.run(['sh', 'deploy/cloud/entrypoint.sh', '--help'], cwd=ROOT,
                                    env={**os.environ, 'PATH': d + ':' + os.environ['PATH']},
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.splitlines(), ['-m', 'offload.worker', '--help'])

    def test_compose_has_outbound_nonroot_gpu_runtime(self):
        import yaml
        compose = yaml.safe_load((ROOT / 'deploy/cloud/compose.yaml').read_text())
        worker = compose['services']['worker']
        self.assertEqual(worker['network_mode'], 'host')
        self.assertEqual(worker['platform'], 'linux/amd64')
        self.assertNotIn('ports', worker)
        self.assertTrue(worker['read_only'])
        self.assertIn('compute,utility,video', worker['environment']['NVIDIA_DRIVER_CAPABILITIES'])
        self.assertEqual(worker['deploy']['resources']['reservations']['devices'][0]['capabilities'], ['gpu'])
        token = next(v for v in worker['volumes'] if v.get('target') == '/run/secrets/worker_token')
        self.assertTrue(token['read_only'])
        self.assertFalse(token['bind']['create_host_path'])

    def test_requirements_preserve_pins_and_gpu_only_ort(self):
        req = (ROOT / 'deploy/cloud/requirements.txt').read_text()
        self.assertIn('onnxruntime-gpu==1.22.0', req)
        self.assertNotIn('\nonnxruntime==', req)
        for pin in ['numpy==1.26.4', 'scipy==1.12.0', 'transformers==4.39.1', 'timm==0.9.16', 'av==15.1.0']:
            self.assertIn(pin, req)


if __name__ == '__main__':
    unittest.main()
