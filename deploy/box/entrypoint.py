#!/usr/bin/env python3
"""Box supervisor (stdlib only): config preflight, then the engine and the engine-only worker.

    entrypoint.py [extra offload.worker args]      # e.g. --duration 600
    entrypoint.py preflight [--health|--config]    # diagnostics, starts nothing

Both children start at once; the worker shows "engine warming up" on its feeds until
the engine answers. SIGTERM/SIGINT are forwarded to both. As soon as either child
exits the other is stopped and the box exits non-zero, so the restart policy brings
both back. HOLOMED_BOX_ENGINE_CMD='' supervises only the worker (the box "unboxed"
next to an engine that already runs, e.g. the Thor's native tv-engine service).
"""
import os
import shlex
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PREFLIGHT = os.path.join(ROOT, 'deploy', 'cloud', 'preflight.py')
BAKED = dict(HOLOMED_WORKER_MODE='engines', HOLOMED_ENGINE_DEFAULT_MODEL='engine_trayvision_tv_h229a',
             HOLOMED_TOKEN_FILE='/run/secrets/worker_token', HOLOMED_STATUS_FILE='/run/holomed/status.json')


def log(message):
    print(f'box: {message}', file=sys.stderr, flush=True)


def main(argv):
    env = dict(BAKED, **os.environ)  # image/run-time env wins over the defaults
    # The engine image listens on 127.0.0.1:$TV_ENGINE_PORT (default 8781); point the worker there unless told otherwise.
    env.setdefault('HOLOMED_ENGINES', f"trayvision=http://127.0.0.1:{env.get('TV_ENGINE_PORT') or '8781'}")
    python = env.get('HOLOMED_BOX_PYTHON') or sys.executable
    if argv[:1] == ['preflight']:
        os.execve(python, [python, PREFLIGHT] + argv[1:], env)
    missing = [k for k in ('HOLOMED_EDGE', 'HOLOMED_FINGERPRINT') if not env.get(k)]
    if missing:
        log('set ' + ' and '.join(missing))
        return 2
    subprocess.run([python, PREFLIGHT, '--config'], env=env, check=True)
    worker = [python, '-m', 'offload.worker', '--edge', env['HOLOMED_EDGE'], '--fingerprint', env['HOLOMED_FINGERPRINT'],
              '--token-file', env['HOLOMED_TOKEN_FILE'], '--worker-id', env.get('HOLOMED_WORKER_ID') or 'tv-box',
              '--decode', 'software', '--threads', env.get('HOLOMED_THREADS') or '4'] + argv
    commands = {}
    engine = shlex.split(env.get('HOLOMED_BOX_ENGINE_CMD', '/opt/engine/run_engine.sh'))
    if engine:
        commands['engine'] = engine
    commands['worker'] = worker
    children, stopping = {}, []

    def stop(signum, _frame):
        stopping.append(signum)
        for child in children.values():
            if child.poll() is None:
                child.send_signal(signum)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    for name, command in commands.items():
        children[name] = subprocess.Popen(command, cwd=ROOT, env=env)
        log(f'started {name} pid {children[name].pid}: {shlex.join(command[:3])} ...')

    while True:  # the first child to exit ends the box
        done = next(((n, c) for n, c in children.items() if c.poll() is not None), None)
        if done:
            break
        time.sleep(.5)
    name, child = done
    log(f'{name} exited with {child.returncode}; stopping the box')
    for other in children.values():
        if other.poll() is None:
            other.terminate()
    deadline = time.monotonic() + 15
    for other in children.values():
        try:
            other.wait(timeout=max(.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            other.kill()
            other.wait()
    if stopping:
        return 0
    return child.returncode or 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
