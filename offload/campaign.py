"""Lossless localhost bridge to the isolated experimental native CUDA recipes.

No campaign, torch or legacy counter imports belong in this process boundary.
The service owns recipe configuration, exact artifact verification and CUDA.
"""
import copy
import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter

PREFIX = 'campaign_'
TAXONOMY = 'instrument_families_v1'
FAMILIES = ['forceps_scissors', 'tweezers_scalpel', 'hand_retractor',
            'rake_retractor', 'long_retractor', 'self_retainer', 'suction']
SEGMENTERS = ('soup_y7_tile', 'y7_tile', 'soup_r1536', 'as05_tile', 'as06_tile')
CLASSIFIERS = ('k1_native_pca', 'k1_axis7', 'k1_query_appearance_fusion', 'k1_axis8_to7', 'k1_mp4', 'k1_mp1')
# Count recipes return generic instrument masks plus one image-level count. The
# count is the service's own value (PB-MAP over the recipe's query probabilities),
# never the legacy Quinn/Quentin counter or a client-side tally.
COUNTERS = ('segcls_count_pbmap',)
MODEL_IDS = SEGMENTERS + CLASSIFIERS + COUNTERS
MAX_RESPONSE = 64 * 1024 * 1024


class RetryableCampaignError(RuntimeError):
    """No result was accepted; keep the feed alive and retry a newer frame."""
    retry_after = 2.0


def is_campaign(model_id):
    return isinstance(model_id, str) and model_id.startswith(PREFIX)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


class CampaignClient:
    def __init__(self, url=None):
        self.url = (os.environ.get('HOLOMED_CAMPAIGN_URL', '') if url is None else url).rstrip('/')
        if self.url:
            u = urllib.parse.urlsplit(self.url)
            if (u.scheme != 'http' or u.hostname not in ('127.0.0.1', 'localhost', '::1')
                    or u.username or u.password or u.path or u.query or u.fragment):
                raise ValueError('campaign service must be a loopback HTTP endpoint')
        self.rows, self.checked_at = [], 0.0

    def _request(self, path, body=None, headers=None, timeout=2):
        if not self.url:
            raise RuntimeError('campaign service is not configured')
        request = urllib.request.Request(self.url + path, data=body, headers=headers or {})
        # The bridge is local and must never pass frames through a system proxy.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=timeout) as response:
                data = response.read(MAX_RESPONSE + 1)
        except urllib.error.HTTPError as exc:
            message = exc.read(4096).decode('utf-8', errors='replace')
            if exc.code == 503 and any(code in message for code in ('inference_busy', 'server_busy')):
                raise RetryableCampaignError('campaign runtime is busy; retrying a newer frame') from exc
            raise RuntimeError(f'campaign runtime HTTP {exc.code}: {message[:240]}') from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            raise RetryableCampaignError('campaign runtime unavailable; retrying a newer frame') from exc
        if len(data) > MAX_RESPONSE:
            raise ValueError('campaign response exceeds the bounded bridge size')
        result = json.loads(data, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite campaign JSON')))
        if not isinstance(result, dict):
            raise ValueError('invalid campaign response')
        return result

    def catalog(self, force=False):
        if not force and self.rows and time.monotonic() - self.checked_at < 15:
            return copy.deepcopy(self.rows)
        source, unavailable = {}, 'campaign service is not configured'
        if self.url:
            try:
                response = self._request('/models')
                if response.get('schema_version') != 1 or not isinstance(response.get('models'), list):
                    raise ValueError('invalid campaign catalog')
                source = {r['id']: r for r in response['models'] if isinstance(r, dict) and r.get('id') in MODEL_IDS}
                unavailable = 'recipe not advertised by campaign runtime'
            except Exception as exc:
                unavailable = str(exc)[:240]
        rows = []
        for mid in MODEL_IDS:
            raw = source.get(mid, {})
            qualified = raw.get('execution', {}).get('default_variant_qualified') is True
            detail = raw.get('qualification', {})
            parity = detail.get('h100_cuda_parity', 'pending') if isinstance(detail, dict) else str(detail)
            qualification = 'H100 variant qualified' if qualified else (
                'Experimental; H100 source replay failed' if 'failed' in parity else 'Experimental; H100 source replay pending')
            enabled = raw.get('enabled') is True
            task = 'segmentation' if mid in SEGMENTERS else 'count' if mid in COUNTERS else 'classification'
            counting = task == 'count'
            rows.append(dict(id=PREFIX + mid, recipe_id=mid, label=mid.replace('_', ' ') + ' — ' + {'segmentation': 'masks', 'count': 'masks + image count'}.get(task, 'masks + families'),
                             kind='campaign', enabled=enabled, reason=raw.get('reason', unavailable),
                             qualification=qualification, qualification_detail=detail, deployable=qualified,
                             input=dict(width=3840, height=2160), output=dict(width=1920, height=1080),
                             classes=list(FAMILIES) if task == 'classification' else ['instrument'],
                             task=task, counter_supported=counting, taxonomy=TAXONOMY,
                             count_source='campaign_recipe' if counting else None,
                             state='idle' if enabled else 'disabled', cached=False,
                             note='Native 4K input required; ' + ('image count from this recipe (PB-MAP); legacy counter unused'
                                                                  if counting else 'automatic counting unavailable')))
        self.rows, self.checked_at = rows, time.monotonic()
        return copy.deepcopy(rows)

    def infer(self, model_id, frame, meta):
        import numpy as np
        mid = model_id[len(PREFIX):] if is_campaign(model_id) else ''
        if mid not in MODEL_IDS:
            raise ValueError('unknown campaign recipe')
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.shape != (2160, 3840, 3):
            raise ValueError('This campaign recipe requires native 3840×2160 input. Select the Native 4K forwarding profile; lower-resolution input cannot be upscaled.')
        identity = 'holomed-' + hashlib.sha256(json.dumps(
            {k: meta[k] for k in ('stream_id', 'session_id', 'config_epoch', 'seq', 'capture_monotonic_us')},
            sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        started = time.monotonic()
        raw = self._request('/infer', np.ascontiguousarray(frame).tobytes(),
                            {'Content-Type': 'application/octet-stream', 'X-Model-ID': mid,
                             'X-Frame-Identity': identity, 'X-Fold': 'L2',
                             'X-Parent-Seed': '42', 'X-Head-Seed': '42'}, timeout=180)
        if raw.get('model_id') != mid or raw.get('frame_identity') != identity:
            raise ValueError('campaign response model/frame identity mismatch')
        metadata = raw.get('metadata', {})
        if (metadata.get('coordinate_space') != 'eval_pixels_1920x1080' or metadata.get('output_mask_hw') != [1080, 1920]
                or metadata.get('input_native_wh') != [3840, 2160]):
            raise ValueError('campaign response coordinate contract mismatch')
        expected_head = 42 if mid in CLASSIFIERS else None
        if (metadata.get('fold'), metadata.get('parent_seed'), metadata.get('head_seed')) != ('L2', 42, expected_head):
            raise ValueError('campaign response variant mismatch')
        instances = raw.get('instances')
        if not isinstance(instances, list) or len(instances) > 10000:
            raise ValueError('invalid campaign instances')
        display = []
        for item in instances:
            cid, name = item.get('class_id'), item.get('class_name')
            if cid is None:
                if name not in ('instrument', 'unknown_family'):
                    raise ValueError('invalid campaign generic/unknown family identity')
                # These are display sentinels, never source family predictions.
                display_id = 7 if name == 'instrument' else 8
                name = name or 'unknown_family'
            elif type(cid) is int and 0 <= cid < len(FAMILIES) and name == FAMILIES[cid]:
                display_id = cid
            else:
                raise ValueError('campaign family identity mismatch')
            score, box, polys = item.get('score'), item.get('xyxy'), item.get('polys')
            if not _finite(score) or not isinstance(box, list) or len(box) != 4 or not all(_finite(x) for x in box):
                raise ValueError('invalid campaign score/box')
            if not isinstance(polys, list):
                raise ValueError('campaign runtime must supply output-pixel polygons')
            display.append(dict(name=name, class_id=display_id, source_class_id=cid,
                                score=score, xyxy=box, polys=polys,
                                source_query_id=item.get('query_id'), prediction_rank=item.get('prediction_rank'),
                                source_instance_id=item.get('id'),
                                raw_family_slot=item.get('raw_family_slot')))
        timings = raw.get('timings_ms', {})
        if not isinstance(timings, dict) or any(not _finite(v) for v in timings.values()):
            raise ValueError('invalid campaign timing data')
        counting = mid in COUNTERS
        count = None
        if counting:
            source = raw.get('count')
            value = source.get('value') if isinstance(source, dict) else None
            ids = source.get('query_ids') if isinstance(source, dict) else None
            # The recipe's count is the number of unique emitted nonempty query
            # masks; every one must arrive, with its query identity, or nothing is accepted.
            if (type(value) is not int or value < 0 or not isinstance(ids, list) or len(ids) != value
                    or len(set(ids)) != value or sorted(i['source_query_id'] for i in display) != sorted(ids)
                    or any(i['source_class_id'] is not None for i in display)):
                raise ValueError('campaign count/mask identity mismatch')
            count = dict(value=value, kind=source.get('kind'), policy=source.get('policy'),
                         pb_map_unclipped=source.get('pb_map_unclipped'), capacity_shortfall=source.get('capacity_shortfall'),
                         masks_empty_on_output_grid=source.get('masks_empty_on_output_grid'),
                         recorded_heldout=source.get('recorded_heldout'), scope=source.get('scope'))
        elapsed = time.monotonic() - started
        record = dict(type='update', uid=identity, seq=meta['seq'], wall=time.time(), source=meta['stream_id'],
                      counter=counting, counter_heads='campaign_pb_map' if counting else 'none', mask_model=model_id,
                      n_inst=len(display), classes=dict(Counter(i['name'] for i in display)), instances=display, stacks=[],
                      t_ms=dict(timings, bridge_total=elapsed * 1000), rate_hz=1/max(elapsed, 1e-9),
                      taxonomy=TAXONOMY, source_taxonomy=raw.get('taxonomy'),
                      campaign=dict(model_id=mid, frame_identity=identity, metadata=metadata,
                                    qualification=raw.get('service', {})), counter_supported=counting)
        if counting:
            record['count'] = count
            record['campaign']['count'] = count
        return record
