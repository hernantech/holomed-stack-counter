"""deploy/box/entrypoint.py: preflight gate, two children, first exit ends the box, signal forwarding."""
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / 'deploy' / 'box' / 'entrypoint.py'


class BoxEntrypointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        token = Path(self.tmp.name) / 'worker_token'
        token.write_text('a' * 64)
        token.chmod(0o600)
        self.env = dict(os.environ, HOLOMED_EDGE='127.0.0.1:1', HOLOMED_FINGERPRINT='b' * 64,
                        HOLOMED_TOKEN_FILE=str(token), HOLOMED_BOX_PYTHON=sys.executable,
                        HOLOMED_STATUS_FILE=str(Path(self.tmp.name) / 'status.json'), PYTHONNOUSERSITE='1')

    def engine(self, code):
        return f'{sys.executable} -c "{code}"'

    def box(self, *args, **env):
        return subprocess.Popen([sys.executable, str(ENTRY), *args], env=dict(self.env, **env),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    def finish(self, process, timeout=20):
        out, err = process.communicate(timeout=timeout)
        return process.returncode, err

    def test_engine_exit_stops_worker_and_box_exits_with_its_code(self):
        started = time.monotonic()
        code, err = self.finish(self.box(HOLOMED_BOX_ENGINE_CMD=self.engine('import sys,time; time.sleep(1); sys.exit(4)')))
        self.assertEqual(code, 4)
        self.assertIn('engine exited with 4; stopping the box', err)
        self.assertLess(time.monotonic() - started, 15)

    def test_worker_exit_stops_engine_and_box_exits_nonzero(self):
        # The worker cannot reach the edge and stops at --duration; the engine would sleep for a minute.
        started = time.monotonic()
        code, err = self.finish(self.box('--duration', '1', HOLOMED_BOX_ENGINE_CMD=self.engine('import time; time.sleep(60)')))
        self.assertEqual(code, 1)
        self.assertIn('worker exited with 0', err)
        self.assertLess(time.monotonic() - started, 15)

    def test_engine_exit_3_is_restarted_in_place(self):
        marker = Path(self.tmp.name) / 'crashed'
        # First start: the live_loop child "died" -> exit 3. Second start: keeps running.
        code = (f'import os,sys,time; p={str(marker)!r}; first=not os.path.exists(p); open(p,\\"a\\").write(\\"x\\"); '
                f'time.sleep(.5); sys.exit(3) if first else time.sleep(60)')
        process = self.box(HOLOMED_BOX_ENGINE_CMD=self.engine(code), HOLOMED_BOX_ENGINE_RESTART_DELAY_S='.2')
        def started_twice():
            return marker.exists() and marker.read_text() == 'xx'
        end = time.monotonic() + 10
        while time.monotonic() < end and not started_twice():
            time.sleep(.1)
        self.assertTrue(started_twice())
        time.sleep(.5)
        self.assertIsNone(process.poll())  # the box (and the worker) kept running
        process.send_signal(signal.SIGTERM)
        code, err = self.finish(process)
        self.assertEqual(code, 0)
        self.assertIn('engine exited with 3; restarting it in 0.2 s (1/5 in 10 minutes', err)
        self.assertEqual(err.count('started engine'), 2)
        self.assertEqual(err.count('started worker'), 1)

    def test_engine_crash_loop_stops_the_box(self):
        code, err = self.finish(self.box(HOLOMED_BOX_ENGINE_CMD=self.engine('import sys,time; time.sleep(.3); sys.exit(3)'),
                                         HOLOMED_BOX_ENGINE_RESTART_DELAY_S='.1', HOLOMED_BOX_ENGINE_MAX_RESTARTS='2'))
        self.assertEqual(code, 3)
        self.assertEqual(err.count('started engine'), 3)
        self.assertIn('2 restarts in 10 minutes; stopping the box', err)

    def test_sigterm_is_forwarded_and_box_exits_cleanly(self):
        process = self.box(HOLOMED_BOX_ENGINE_CMD=self.engine('import time; time.sleep(60)'))
        time.sleep(1.5)
        self.assertIsNone(process.poll())
        process.send_signal(signal.SIGTERM)
        code, err = self.finish(process)
        self.assertEqual(code, 0)

    def test_empty_engine_command_supervises_only_the_worker(self):
        code, err = self.finish(self.box('--duration', '1', HOLOMED_BOX_ENGINE_CMD=''))
        self.assertEqual(code, 1)
        self.assertNotIn('started engine', err)
        self.assertIn('started worker', err)

    def test_config_preflight_gates_start(self):
        Path(self.env['HOLOMED_TOKEN_FILE']).chmod(0o644)
        code, err = self.finish(self.box(HOLOMED_BOX_ENGINE_CMD=self.engine('import time; time.sleep(60)')))
        self.assertNotEqual(code, 0)
        self.assertNotIn('started', err)
        env = {k: v for k, v in self.env.items() if k != 'HOLOMED_EDGE'}
        process = subprocess.run([sys.executable, str(ENTRY)], env=env, capture_output=True, text=True, timeout=20)
        self.assertEqual(process.returncode, 2)
        self.assertIn('HOLOMED_EDGE', process.stderr)

    def test_children_get_engine_only_env_and_engine_url_follows_tv_engine_port(self):
        show = 'import os,sys; print([os.environ.get(k) for k in (\\"HOLOMED_WORKER_MODE\\",\\"HOLOMED_ENGINES\\",\\"HOLOMED_ENGINE_DEFAULT_MODEL\\")], file=sys.stderr); sys.exit(4)'
        env = {k: v for k, v in self.env.items() if k not in ('HOLOMED_ENGINES', 'HOLOMED_WORKER_MODE', 'HOLOMED_ENGINE_DEFAULT_MODEL')}
        process = subprocess.run([sys.executable, str(ENTRY)], capture_output=True, text=True, timeout=20,
                                 env=dict(env, TV_ENGINE_PORT='8790', HOLOMED_BOX_ENGINE_CMD=self.engine(show)))
        self.assertEqual(process.returncode, 4)
        self.assertIn("['engines', 'trayvision=http://127.0.0.1:8790', 'engine_trayvision_tv_h229a']", process.stderr)

    def test_preflight_subcommand_runs_diagnostics_only(self):
        process = subprocess.run([sys.executable, str(ENTRY), 'preflight', '--config'], env=self.env,
                                 capture_output=True, text=True, timeout=20)
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        self.assertIn('"config"', process.stdout)


if __name__ == '__main__':
    unittest.main()
