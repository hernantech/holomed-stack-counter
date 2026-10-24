#!/usr/bin/env python
"""link_check.py - drive a running server (the Jetson's or the Mac's app with --tablet) through the tablet link, as the tablet
does: video, labels and state arrive, then every command the tablet sends and the state it should lead to.

  python tablet/jetson/link_check.py HOST:PORT --token-file F [--code 123456] [--steps power,toggle,counter,mask,record,snapshot,source]
      --code pairs first (the token is saved to --token-file, 0600); later runs say hello with the saved token.
      --cams cam102,cam129   the cameras the source step switches through (they must be safe to open: see the README)
      --mask t1s_all         the registry model the mask step switches to (and back)

Each step prints ok / FAIL with the time it took; exit 1 on any FAIL. It sends only the link's own commands (view only: no camera
settings exist in the protocol).
"""
import argparse
import collections
import json
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), 'mac', 'gui'))
import tablet_link as TL  # noqa: E402

FAILS = []


class Client:
    def __init__(self, host, port, token=None, code=None, token_file=None):
        self.p = TL.Probe(host, port)
        self.state, self.labels, self.videos, self.replies = None, collections.deque(maxlen=50), 0, {}
        self.keys, self.vseq = 0, collections.deque(maxlen=200)
        self.cv = threading.Condition()
        self.welcome, self.err, self.n = None, None, 0
        if code:
            self.p.send(dict(t='pair', code=code, device='link_check', name='link_check'))
            kind, m = self.p.recv()
            if m.get('t') != 'paired':
                raise SystemExit(f'pairing failed: {m}')
            token = m['token']
            if token_file:
                fd = os.open(token_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with os.fdopen(fd, 'w') as f:
                    f.write(token)
        else:
            self.p.send(dict(t='hello', token=token, device='link_check', v=TL.PROTO))
        threading.Thread(target=self._rx, daemon=True).start()

    def _rx(self):
        try:
            while True:
                kind, m = self.p.recv(timeout=30)
                with self.cv:
                    if kind == 'video':
                        self.videos += 1
                        self.keys += m['key']
                        self.vseq.append(m['seq'])
                    elif m['t'] == 'state':
                        self.state = m
                    elif m['t'] == 'labels':
                        self.labels.append(m)
                    elif m['t'] == 'reply':
                        self.replies[m.get('id')] = m
                    elif m['t'] == 'welcome':
                        self.welcome = m
                    elif m['t'] == 'error':
                        self.err = m
                    self.cv.notify_all()
        except Exception as e:
            with self.cv:
                self.err = dict(error=repr(e))
                self.cv.notify_all()

    def cmd(self, op, timeout=20, **args):
        self.n += 1
        cid = self.n
        self.p.send(dict(t='cmd', id=cid, op=op, args=args))
        with self.cv:
            self.cv.wait_for(lambda: cid in self.replies or self.err, timeout)
            return self.replies.get(cid) or dict(ok=False, error=f'no reply ({self.err})')

    def wait(self, pred, timeout):
        t0 = time.monotonic()
        with self.cv:
            ok = self.cv.wait_for(lambda: self.state is not None and _safe(pred, self.state), timeout)
        return ok, time.monotonic() - t0


def _safe(pred, st):
    try:
        return bool(pred(st))
    except Exception:
        return False


def check(cond, what):
    print(('ok   ' if cond else 'FAIL ') + what, flush=True)
    if not cond:
        FAILS.append(what)


def step(c, name, op, args, pred, timeout, note=''):
    t0 = time.monotonic()
    r = c.cmd(op, **args)
    if not r.get('ok'):
        check(False, f"{name}: {op} {args} refused: {r.get('error')}")
        return False
    ok, dt = c.wait(pred, timeout)
    check(ok, f'{name}: {op} {args} -> {note} in {time.monotonic() - t0:.1f} s')
    return ok


def updates_after(c, n0, timeout):
    t0 = time.monotonic()
    with c.cv:
        c.cv.wait_for(lambda: c.state is not None and (c.state.get('updates') or 0) > n0, timeout)
    return (c.state.get('updates') or 0) > n0, time.monotonic() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('target')
    ap.add_argument('--token-file', required=True)
    ap.add_argument('--code')
    ap.add_argument('--steps', default='basics,power,toggle,counter,mask,record,snapshot,source')
    ap.add_argument('--cams', default='cam102,cam129')
    ap.add_argument('--mask', default='t1s_all')
    a = ap.parse_args()
    host, port = a.target.rsplit(':', 1)
    token = None if a.code else open(a.token_file).read().strip()
    c = Client(host, int(port), token=token, code=a.code, token_file=a.token_file)
    steps = a.steps.split(',')
    ok, _ = c.wait(lambda s: True, 15)
    check(ok and c.welcome is not None, f"welcome {c.welcome and c.welcome.get('server')}, video {c.welcome and c.welcome.get('video')}")
    st = c.state or {}
    if 'basics' in steps:
        time.sleep(6)
        with c.cv:
            v, k, labs = c.videos, c.keys, list(c.labels)
        src = (c.state or {}).get('source') or {}
        check(v > 0 and k > 0, f"video: {v} access units in 6 s ({k} keyframes), source {src.get('label')} {src.get('status')} {src.get('fps')} fps")
        check(bool(labs) or (c.state or {}).get('power', {}).get('state') != 'running',
              f"labels: {len(labs)}; last seq {labs[-1]['seq'] if labs else None}, stacks "
              f"{[(s.get('track'), s.get('shown')) for s in labs[-1]['stacks']] if labs else None}")
    if 'power' in steps:
        step(c, 'pause', 'power', dict(state='paused'), lambda s: s['power']['state'] == 'paused', 5, 'paused')
        n0 = c.state.get('updates') or 0
        time.sleep(4)
        check((c.state.get('updates') or 0) == n0, f"paused: no update in 4 s ({c.state.get('updates')} vs {n0})")
        step(c, 'resume', 'power', dict(state='running'), lambda s: s['power']['state'] == 'running', 5, 'running')
        ok, dt = updates_after(c, n0, 30)
        check(ok, f'first update {dt:.1f} s after Run (from Pause)')
        step(c, 'off', 'power', dict(state='off'), lambda s: s['power']['state'] == 'off' and s['runtime']['masker'] == 'unloaded', 30,
             'off, models unloaded')
        p = c.state['power']
        print(f"info off: unload {p.get('unload_s')} s, RSS {p.get('rss_before_gb')} -> {p.get('rss_after_gb')} GB", flush=True)
        n0 = c.state.get('updates') or 0
        step(c, 'run', 'power', dict(state='running'), lambda s: s['power']['state'] == 'running', 5, 'running')
        ok, dt = updates_after(c, n0, 90)
        check(ok, f"first update {dt:.1f} s after Run (from Off: reload), power {c.state['power'].get('first_update_s')} s")
    if 'toggle' in steps:
        for k in ('boxes', 'points', 'instances', 'overlay', 'heat'):
            cur = bool(c.state['toggles'][k])
            step(c, f'toggle {k}', 'toggle', {k: not cur}, lambda s, k=k, v=not cur: s['toggles'][k] == v, 5, f'{k} {not cur}')
            step(c, f'toggle {k} back', 'toggle', {k: cur}, lambda s, k=k, v=cur: s['toggles'][k] == v, 5, f'{k} {cur}')
        step(c, 'minp', 'toggle', dict(minp=0.4), lambda s: abs(s['toggles']['minp'] - 0.4) < 1e-6, 5, 'minp 0.4')
        step(c, 'minp back', 'toggle', dict(minp=0.2), lambda s: abs(s['toggles']['minp'] - 0.2) < 1e-6, 5, 'minp 0.2')
    if 'counter' in steps:
        for cid in ('quinn_x3', 'quentin_last_s1', 'pool_v1'):
            step(c, f'counter {cid}', 'counter', dict(id=cid), lambda s, cid=cid: s['models']['counter']['selected'] == cid, 5, f'selected {cid}')
        n0 = c.state.get('updates') or 0
        ok, dt = updates_after(c, n0, 30)
        lab = c.labels[-1] if c.labels else {}
        check(ok and lab.get('counter_heads') == 'pool_v1', f"next update with counter_heads {lab.get('counter_heads')} ({dt:.1f} s)")
    if 'mask' in steps:
        opts = {o['id']: o for o in c.state['models']['mask']['options']}
        print('info mask models: ' + ', '.join(f"{i}{'' if o['enabled'] else ' (off: ' + o['reason'][:40] + ')'}" for i, o in opts.items()), flush=True)
        if a.mask in opts and opts[a.mask]['enabled']:
            step(c, f'mask {a.mask}', 'mask_model', dict(id=a.mask), lambda s: s['models']['mask']['active'] == a.mask, 120, f'{a.mask} active')
            n0 = c.state.get('updates') or 0
            ok, dt = updates_after(c, n0, 60)
            lab = c.labels[-1] if c.labels else {}
            o = {x['id']: x for x in c.state['models']['mask']['options']}[a.mask]
            check(ok and lab.get('mask_model') == a.mask, f"update with mask_model {lab.get('mask_model')} ({dt:.1f} s; load {o.get('load_s')} s, "
                                                       f"warm-up {o.get('warm_s')} s, sha256 ok {o.get('sha_ok')})")
            step(c, 'mask back', 'mask_model', dict(id='seg7_432'), lambda s: s['models']['mask']['active'] == 'seg7_432', 30, 'seg7_432 active')
        else:
            check(False, f'mask model {a.mask} not available here')
    if 'record' in steps:
        r = c.cmd('record', on=True)
        check(r.get('ok') and r.get('recording', {}).get('on'), f"record on: {r.get('error') or (r.get('recording') or {}).get('dir')}")
        time.sleep(8)
        r = c.cmd('record', on=False)
        rec = (r.get('recording') or {}).get('last') or {}
        check(r.get('ok') and not r['recording']['on'] and rec.get('labels', 0) >= 1,
              f"record off: {rec.get('labels')} labels, {rec.get('elapsed_s')} s, files {sorted((rec.get('files') or {}).keys())}, "
              f"sizes {rec.get('sizes')}, raw parts {rec.get('raw_parts')}, error {rec.get('error')}")
    if 'snapshot' in steps:
        r = c.cmd('snapshot')
        check(r.get('ok'), f"snapshot: {(r.get('snapshot') or {}).get('files') or r.get('error')}")
    if 'source' in steps:
        for cam in a.cams.split(',') + [a.cams.split(',')[0]]:
            step(c, f'source {cam}', 'source', dict(kind=cam), lambda s, cam=cam: s['source']['kind'] == cam and s['source']['status'] == 'live',
                 40, f'{cam} live')
            with c.cv:
                v0 = c.videos
            time.sleep(4)
            src = c.state['source']
            check(c.videos > v0, f"{cam}: video {c.videos - v0} AUs in 4 s, {src.get('label')} {src.get('fps')} fps, "
                                 f"decoder {src.get('decode_fps')} fps, {src.get('decode_errors')} errors; link {c.welcome and c.state['link'].get('video_mode')}")
    c.p.close()
    print('LINK CHECK ' + ('PASSED' if not FAILS else f'FAILED ({len(FAILS)}): ' + '; '.join(FAILS)), flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
