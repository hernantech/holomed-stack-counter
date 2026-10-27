#!/usr/bin/env python3
"""Separate config/runtime/model/link checks; default/help are stdlib-only.

No check downloads weights or starts listeners. --runtime imports CUDA libraries
and runs a tiny allocation, but never loads inference weights. --health reads
only the worker's atomic heartbeat; it cannot manufacture model/link readiness.
"""
import argparse
import ctypes
import json
import ipaddress
import math
import os
from pathlib import Path
import re
import stat
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def check_config(edge, fingerprint, token_file):
    errors = []
    try:
        host, port = edge.rsplit(':', 1)
        if not host or not 1 <= int(port) <= 65535:
            raise ValueError
    except (ValueError, AttributeError):
        errors.append('edge must be HOST:PORT')
    if not re.fullmatch(r'[0-9a-fA-F]{64}', fingerprint.replace(':', '')):
        errors.append('fingerprint must be a trusted 64-hex-digit SHA256')
    try:
        path = Path(token_file)
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600:
            errors.append('worker token must be a regular mode-0600 file')
        token = path.read_text(encoding='ascii').strip()
        if len(token) < 32 or any(ord(c) < 33 or ord(c) > 126 for c in token):
            errors.append('worker token must contain at least 32 ASCII characters; use 32 random bytes encoded as hex')
    except (OSError, UnicodeError):
        errors.append('worker token cannot be read')
    return dict(ok=not errors, errors=errors)


def check_viewers(port, host, folder, max_clients):
    errors = []
    try:
        port, max_clients = int(port), int(max_clients)
        if port == 0:
            return dict(ok=True, enabled=False)
        if not 1 <= port <= 65535 or not 1 <= max_clients <= 64:
            errors.append('viewer port must be 1..65535 and max viewers 1..64')
        ip = ipaddress.ip_address(host)
        if ip.version != 4 or not (ip.is_loopback or ip in ipaddress.ip_network('100.64.0.0/10')):
            errors.append('viewer host must be a literal IPv4 loopback or Tailscale IP')
    except (ValueError, TypeError):
        errors.append('viewer port/count or host invalid; use a literal loopback or Tailscale IP')
    if not folder or not Path(folder).is_absolute():
        errors.append('viewer folder must be an absolute persistent pairing path')
    return dict(ok=not errors, enabled=True, errors=errors)


def check_models(data_root):
    sys.path.insert(0, str(ROOT / 'tools'))
    import model_bundle
    manifest = model_bundle.read_manifest()
    ok = model_bundle.installed(data_root, manifest)
    return dict(ok=ok, bundle=manifest['version'], verified_receipt=ok,
                detail='verified bundle receipt matches file stats' if ok else
                'verified bundle missing/changed; run tools/fetch_models.py --bundle --dest DATA_ROOT')


def check_runtime():
    report = dict(ok=False, decoder='software', errors=[])
    try:
        import torch  # preload CUDA/cuDNN before importing ORT
        import onnxruntime as ort
        import av
        import MultiScaleDeformableAttention
        report.update(torch=torch.__version__, cuda=torch.version.cuda,
                      cudnn=torch.backends.cudnn.version(), ort=ort.__version__, av=av.__version__)
        for codec in ('h264', 'hevc'):
            av.CodecContext.create(codec, 'r')
        report['providers'] = ort.get_available_providers()
        if 'CUDAExecutionProvider' not in report['providers']:
            raise RuntimeError('ONNX Runtime CUDA provider is unavailable')
        if not torch.cuda.is_available():
            raise RuntimeError('PyTorch cannot access a CUDA GPU; CPU fallback is disabled')
        capability = torch.cuda.get_device_capability(0)
        report.update(gpu=torch.cuda.get_device_name(0), capability=list(capability),
                      compiled_architectures=torch.cuda.get_arch_list())
        if capability not in ((9, 0), (12, 0)):
            raise RuntimeError('This image targets H100 sm_90 and RTX PRO 6000 Blackwell sm_120')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        (torch.ones(1, device='cuda', dtype=torch.float32) + 1).cpu()
        report.update(ok=True, precision='fp32', tf32=False)
    except Exception as exc:
        report['errors'].append(f'{type(exc).__name__}: {exc}')
    try:
        ctypes.CDLL('libnvcuvid.so.1')
        report['nvcuvid_available'] = True
    except OSError:
        report['nvcuvid_available'] = False
    report['nvdec_required'] = False
    report['detail'] = 'Runtime probe only; actual CUDA model sessions are reported by the worker'
    return report


def check_health(status_file, max_age=15):
    report = dict(ok=False, process=dict(alive=False), link=dict(connected=False), models=dict(ready=False))
    try:
        path = Path(status_file)
        if path.stat().st_size > 1024 * 1024:
            raise ValueError('oversized status receipt')
        status = json.loads(path.read_text())
        age = time.monotonic() - float(status['updated_monotonic'])
        if not math.isfinite(age):
            raise ValueError('invalid heartbeat time')
        alive = 0 <= age <= max_age
        connected = status.get('connected') is True
        ready = status.get('ready') is True
        idle = status.get('power', {}).get('state') in ('paused', 'off')
        errors = [status.get('error')]
        for section in ('runtime', 'models'):
            details = status.get(section)
            if isinstance(details, dict):
                errors.append(details.get('error'))
        feeds = status.get('feeds')
        if feeds is not None:
            if not isinstance(feeds, dict) or not feeds:
                errors.append('no valid feed descriptors')
                ready, idle = False, False
            else:
                policy = status.get('policy') or status.get('portal', {}).get('policy', {})
                requested = policy.get('inference_feeds')
                if requested is None:
                    requested = [fid for fid, feed in feeds.items()
                                 if isinstance(feed, dict) and feed.get('inference_enabled') is True]
                if not isinstance(requested, list) or any(fid not in feeds for fid in requested):
                    errors.append('requested inference feed missing')
                    requested = list(feeds)
                    ready, idle = False, False
                feed_reports = {}
                for fid, feed in feeds.items():
                    if not isinstance(feed, dict):
                        errors.append(f'{fid}: invalid feed descriptor')
                        feed_reports[fid] = dict(ok=False, ready=False)
                        continue
                    ferr = [feed.get('error')]
                    for section in ('runtime', 'models', 'source'):
                        details = feed.get(section)
                        if isinstance(details, dict):
                            ferr.append(details.get('error'))
                    ferr = [str(e) for e in ferr if e]
                    errors.extend(f'{fid}: {e}' for e in ferr)
                    needed = fid in requested
                    feed_ready = feed.get('ready') is True
                    paused = feed.get('power', {}).get('state') in ('paused', 'off')
                    feed_ok = not ferr and (not needed or feed_ready or paused)
                    feed_reports[fid] = dict(ok=feed_ok, ready=feed_ready, inference_enabled=needed)
                ready = bool(requested) and all(feed_reports.get(fid, {}).get('ready') for fid in requested)
                idle = all(feed_reports.get(fid, {}).get('ok') for fid in feeds)
                report['feeds'] = feed_reports
        errors = [str(error) for error in errors if error]
        report.update(process=dict(alive=alive, heartbeat_age_seconds=round(age, 1)),
                      link=dict(connected=alive and connected), models=dict(ready=alive and ready),
                      ok=alive and connected and not errors and (ready or idle))
        if errors:
            report['error'] = '; '.join(dict.fromkeys(errors))
    except (OSError, ValueError, TypeError, KeyError):
        report['detail'] = 'Worker heartbeat missing or invalid; readiness unknown'
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', action='store_true', help='validate endpoint, pin and token permissions; no network')
    parser.add_argument('--runtime', action='store_true', help='import CUDA/PyAV/ops and run tiny CUDA allocation; no models')
    parser.add_argument('--models', action='store_true', help='check existing verified bundle receipt; no downloads')
    parser.add_argument('--health', action='store_true', help='read live process/link/model heartbeat')
    parser.add_argument('--status-file', default=os.environ.get('HOLOMED_STATUS_FILE', '/run/holomed/status.json'))
    parser.add_argument('--data-root', default=os.environ.get('HOLOMED_ROOT', '/data'))
    args = parser.parse_args()
    report = {}
    if args.config:
        report['config'] = check_config(os.environ.get('HOLOMED_EDGE', ''),
                                        os.environ.get('HOLOMED_FINGERPRINT', ''),
                                        os.environ.get('HOLOMED_TOKEN_FILE', '/run/secrets/worker_token'))
    if args.config:
        report['viewers'] = check_viewers(os.environ.get('HOLOMED_VIEWERS', '0'),
                                          os.environ.get('HOLOMED_VIEWER_HOST', '127.0.0.1'),
                                          os.environ.get('HOLOMED_VIEWER_FOLDER', '/data/viewers'),
                                          os.environ.get('HOLOMED_MAX_VIEWERS', '8'))
    if args.runtime:
        report['runtime'] = check_runtime()
    if args.models:
        report['models'] = check_models(args.data_root)
    if args.health:
        report['health'] = check_health(args.status_file)
    if not report:
        report['info'] = dict(ok=True, detail='Choose --config, --runtime, --models or --health; no probes run')
    print(json.dumps(report, allow_nan=False, sort_keys=True))
    return 0 if all(r['ok'] for r in report.values()) else 1


if __name__ == '__main__':
    sys.exit(main())
