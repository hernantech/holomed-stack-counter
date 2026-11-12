"""Multi-read vote for engine models (designs/engine_contract_spec.md §6). Engines stay stateless.

The worker sees the video, so it owns the count procedure Sean validated in TrayVision 0.5.1:
a stillness gate starts one count per still period, each count reads the newest frame N times
(>= interval_s apart), islands are matched across reads and voted, and islands whose reads
disagreed (CHECK) are read again until the last `equal` values agree or `cap` extra reads.
Value rules reproduce Sean's history.json (458/458 island finals, 88/88 totals, 74/74
re-checks; tests/test_engine_vote.py). Nothing here is engine-specific: a model opts in with
`counting.vote` in GET /models.
"""
import copy
import math
import statistics
import sys
import time
import threading
from collections import Counter

HEARTBEAT_S = 1.0


def parse_vote(block):
    """`counting.vote` from /models -> normalized dict; ValueError with the reason when invalid."""
    if not isinstance(block, dict):
        raise ValueError('vote must be an object')

    def number(key, default, lo, hi, kind=float):
        v = block.get(key, default)
        if type(v) not in ((int,) if kind is int else (int, float)) or not math.isfinite(v) or not lo <= v <= hi:
            raise ValueError(f'vote.{key} out of range')
        return v
    reads = number('reads', 3, 1, 9, int)
    interval = number('interval_s', 1.0, 0, 60)
    match = number('match', .08, 1e-9, 1)
    floor = number('floor', 1, 0, 1000, int)
    fixed = block.get('fixed_sources', [])
    if not isinstance(fixed, list) or len(fixed) > 16 or any(not isinstance(s, str) or not 0 < len(s) <= 64 for s in fixed):
        raise ValueError('vote.fixed_sources must be a list of short strings')
    recheck = block.get('recheck', {})
    if not isinstance(recheck, dict):
        raise ValueError('vote.recheck must be an object')
    equal, cap = recheck.get('equal', 3), recheck.get('cap', 9)
    if type(equal) is not int or not 1 <= equal <= 9 or type(cap) is not int or not 0 <= cap <= 50:
        raise ValueError('vote.recheck out of range')
    return dict(reads=reads, interval_s=float(interval), match=float(match), floor=floor,
                fixed_sources=list(fixed), recheck=dict(equal=equal, cap=cap))


def parse_polygon(scene):
    """`scene.polygon` (normalised 0..1, >= 3 points) -> list of [x, y]; None when absent."""
    if scene is None:
        return None
    poly = scene.get('polygon') if isinstance(scene, dict) else 'bad'
    if poly is None:
        return None
    if (not isinstance(poly, list) or not 3 <= len(poly) <= 256
            or any(not isinstance(p, list) or len(p) != 2 or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in p)
                   for p in poly)):
        raise ValueError('scene.polygon must be 3..256 normalised [x, y] points')
    return [[float(x), float(y)] for x, y in poly]


def mode_or_median(values):
    """The strict mode if one value is more frequent than every other, else round-half-up median."""
    ranked = Counter(values).most_common()
    if len(ranked) == 1 or ranked[0][1] > ranked[1][1]:
        return ranked[0][0]
    return int(math.floor(statistics.median(values) + .5))


def settled(seq, equal):
    """The value once the last `equal` values of a re-check sequence agree, else None."""
    return seq[-1] if len(seq) >= equal and len(set(seq[-equal:])) == 1 else None


def islands_of(read_instances, cfg, grid=(1920, 1080)):
    """Counted instances of one engine read -> vote islands {cx, cy, value, fixed, inst} in engine order."""
    out = []
    for inst in read_instances:
        count = inst.get('count')
        if not isinstance(count, dict):
            continue  # drawn, not counted
        x0, y0, x1, y1 = inst['xyxy']
        cx, cy = inst['centre'] if inst.get('centre') is not None else ((x0 + x1) / 2, (y0 + y1) / 2)
        out.append(dict(cx=cx / grid[0], cy=cy / grid[1], value=count.get('value'),
                        fixed=count.get('source') in cfg['fixed_sources'], inst=inst))
    return out


def _mean(members, key):
    return sum(m[1][key] for m in members) / len(members)


def cluster(reads, match):
    """reads = [[island, ...], ...] -> clusters of (read index, island) (vote.py:37-55)."""
    clusters = []
    for ri, islands in enumerate(reads):
        for island in islands:
            best, best_d = None, match
            for c in clusters:
                if any(m[0] == ri for m in c):
                    continue
                d = max(abs(_mean(c, 'cx') - island['cx']), abs(_mean(c, 'cy') - island['cy']))
                if d < best_d:
                    best, best_d = c, d
            if best is None:
                clusters.append([(ri, island)])
            else:
                best.append((ri, island))
    kmax = max((len(r) for r in reads), default=0)
    while len(clusters) > kmax:  # never more islands than any single read saw: merge the closest read-disjoint pair
        best = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                if {m[0] for m in clusters[i]} & {m[0] for m in clusters[j]}:
                    continue
                d = abs(_mean(clusters[i], 'cx') - _mean(clusters[j], 'cx')) + abs(_mean(clusters[i], 'cy') - _mean(clusters[j], 'cy'))
                if best is None or d < best[0]:
                    best = (d, i, j)
        if best is None:
            break
        clusters[best[1]] += clusters.pop(best[2])
    return clusters


FRESHNESS = ('held', 'provisional')


def engine_flags(members):
    """The engine's freshness flags on the reads that gave an island a value. One carried (held) or provisional read
    makes the voted island carried or provisional: a vote over mixed reads never shows a carried count as fresh."""
    counts = [m['inst'].get('count') or {} for m in members if m['value'] is not None]
    return {key: True for key in FRESHNESS if any(c.get(key) is True for c in counts)}


def island_value(members, cfg):
    """(count or None, check, measured reads, null reads) of one cluster's members (islands).

    A member whose engine count is null ("could not count this island on this frame") is a missing read for
    that island: it never becomes a value, and never the floor, so an engine bug cannot inflate a total.
    An island with no counted read at all stays unknown (None, shown as "-")."""
    nulls = sum(1 for m in members if m['value'] is None)
    members = [m for m in members if m['value'] is not None]
    if not members:
        return None, False, [], nulls
    fixed = [m for m in members if m['fixed']]
    if 2 * len(fixed) > len(members):  # a fixed rule constant ("other tool counts 1") wins as a label; a tie goes to measured
        return mode_or_median([m['value'] for m in fixed]), False, [], nulls
    h = [m['value'] for m in members if not m['fixed']]
    rd = h + [0] * len(fixed)  # a fixed member in a measured island enters the vote as 0 (Sean's split namer call)
    return max(mode_or_median(rd), cfg['floor']), len(set(h)) > 1, h, nulls


def _total(islands):
    """Sum of the island counts, or None while any island is unknown (an unknown never counts as 0 or 1)."""
    counts = [i['count'] for i in islands]
    return None if any(c is None for c in counts) else sum(counts)


def vote(reads, cfg):
    """reads = [dict(islands=[...], total=engine count.value), ...] -> dict(islands, total, frame_totals)."""
    per_read = [r['islands'] for r in reads]
    n = sum(1 for islands in per_read if islands) or len(per_read)  # a read with no island does not outvote the others
    islands = []
    for c in cluster(per_read, cfg['match']):
        if 2 * len(c) < n:
            continue  # seen in fewer than half the reads
        count, check, h, nulls = island_value([m[1] for m in c], cfg)
        latest = max(c, key=lambda m: m[0])[1]
        islands.append(dict(cx=_mean(c, 'cx'), cy=_mean(c, 'cy'), count=count, check=check, reads=h, n_seen=len(c),
                            null_reads=nulls, fixed=latest['fixed'], inst=latest['inst'],
                            engine_flags=engine_flags([m[1] for m in c])))
    islands.sort(key=lambda i: (i['cy'], i['cx']))
    return dict(islands=islands, total=_total(islands), frame_totals=[r.get('total') for r in reads])


class Recheck:
    """Read CHECK islands again until their last `equal` values agree, or `cap` extra reads (app.py:458-514)."""
    def __init__(self, final, cfg):
        self.final, self.cfg = final, cfg
        self.open = [i for i, island in enumerate(final['islands']) if island['check'] is True]
        for i in self.open:
            final['islands'][i]['check'] = 'open'
        self.odd = self.extra = 0
        self.last_t = None

    def add(self, read, t):
        """One extra read -> 'skip' | 'restart' | 'continue' | 'resolved' | 'cap'. Every read sent counts toward the cap."""
        self.last_t = t
        self.extra += 1
        islands, final = read['islands'], self.final['islands']
        if len(islands) != len(final):  # the engine split or merged an island on this read
            self.odd += 1
            return 'skip' if self.odd < 2 else 'restart'  # twice in a row: the tray really changed
        self.odd, used = 0, set()
        equal, match, floor = self.cfg['recheck']['equal'], self.cfg['match'], self.cfg['floor']
        for i in self.open:
            island = final[i]
            if island['check'] != 'open':
                continue
            near = sorted((max(abs(x['cx'] - island['cx']), abs(x['cy'] - island['cy'])), j)
                          for j, x in enumerate(islands) if j not in used)
            near = [q for q in near if q[0] < match]
            if not near:
                continue
            j = near[0][1]
            used.add(j)
            x = islands[j]
            if x['value'] is None:  # a null count is a missing read for this island, not a value
                island['null_reads'] = island.get('null_reads', 0) + 1
                continue
            v = x['value'] if x['fixed'] else max(floor, x['value'])
            island['engine_flags'] = dict(island.get('engine_flags', {}), **engine_flags([x]))  # a later read cannot erase a held one
            island['reads'] = island['reads'] + [v]
            if settled(island['reads'], equal) is not None:
                island.update(count=v, check='resolved')
        self.final['total'] = _total(final)
        if all(final[i]['check'] == 'resolved' for i in self.open):
            return 'resolved'
        if self.extra >= self.cfg['recheck']['cap']:
            for i in self.open:
                if final[i]['check'] == 'open':
                    final[i]['check'] = 'unresolved'
            return 'cap'
        return 'continue'


class SceneGate:
    """Sean's stillness rule (app.py:101-123): blurred 480-wide grey difference inside the scene polygon.

    One change from Sean's 5 fps gate: the mean brightness shift inside the polygon is removed before the
    difference is taken. Across a blocking ~4 s read the gate compares frames seconds apart, and sun or exposure
    drift alone moved an untouched tray's energy to 3.46 (mean grey 84.8 -> 87.9) on Thor re-check frames;
    compensated it is 1.29, and frames without a lighting step change by < 0.25."""
    def __init__(self, polygon=None, energy_thr=2.0, still_s=1.0, width=480):
        self.polygon, self.thr, self.still_s, self.sw = polygon, energy_thr, still_s, width
        self.prev = self.mask = self.still_since = None
        self.shape = None
        self.energy, self.moving, self.period = math.inf, True, 0

    def update(self, frame, t):
        """-> True when the scene moved on this frame (the first frame counts as moved)."""
        import cv2
        import numpy as np
        h, w = frame.shape[:2]
        sh = max(1, int(round(h * self.sw / w)))
        g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, (self.sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if self.shape != g.shape:  # first frame or the source size changed
            self.shape, self.prev = g.shape, None
            self.mask = np.ones(g.shape, bool)
            if self.polygon:
                mask = np.zeros(g.shape, np.uint8)
                cv2.fillPoly(mask, [np.array([[x * self.sw, y * sh] for x, y in self.polygon], np.int32)], 1)
                self.mask = mask.astype(bool)
        if self.prev is None:
            self.energy = math.inf
        else:
            d = (g.astype(np.float32) - self.prev.astype(np.float32))[self.mask]
            self.energy = float(np.abs(d - d.mean()).mean())  # a uniform brightness step is not movement
        self.prev = g
        if self.energy > self.thr:
            self.moving, self.still_since = True, None
            return True
        if self.still_since is None:
            self.still_since = t
        if self.moving and t - self.still_since >= self.still_s:
            self.moving = False
            self.period += 1  # a new still period: one count per still period
        return False


class VoteSession:
    """One per feed per configure. step(frame, meta) -> record | None replaces the single engine read.

    read_fn(frame, meta) -> the registry's grid-scaled read (EngineRegistry.read). to_record(read, meta, items, count, vote,
    assign=True) -> an update record (EngineRegistry.to_record with the feed's tracker; assign=False leaves the tracker alone).
    blank_read: a read-shaped context with no instances, so MOVING can emit empty records before the first read."""
    def __init__(self, read_fn, to_record, cfg, gate, log=None, clock=time.monotonic, blank_read=None):
        self.read_fn, self.to_record, self.cfg, self.gate = read_fn, to_record, cfg, gate
        self.blank_read = blank_read
        self.log = log or (lambda line: print(line, file=sys.stderr, flush=True))
        self.clock = clock
        self.state, self.job, self.final, self.recheck = 'MOVING', None, None, None
        self.last_record, self.last_emit_t, self.last_read_ms, self.last_read = None, None, 0., None
        self.stats = dict(finals=0, checks=0, resolved=0, unresolved=0, restarts=0, voided=0)
        self.feed = None
        self.recount_lock = threading.Lock()
        self.recount_pending = False

    def request_recount(self):
        with self.recount_lock:
            self.recount_pending = True

    def _take_recount(self):
        with self.recount_lock:
            pending, self.recount_pending = self.recount_pending, False
        if pending:
            self._void('requested')
            self.stats['restarts'] += 1
            self.last_emit_t = None
            if self.last_read is not None:  # the empty records until the next read must not repeat the old read's alerts
                self.last_read = dict(self.last_read, raw={k: v for k, v in self.last_read['raw'].items() if k != 'alerts'})
        return pending

    # --- emission -------------------------------------------------------------------------------------------------
    def _emit(self, record, t):
        self.last_record, self.last_emit_t = record, t
        return record

    def heartbeat(self, meta, empty=False):
        """The last record re-stamped for this frame, at most once per second (keeps edge and clients from going stale)."""
        t = meta['capture_monotonic_us'] / 1e6
        if self.last_emit_t is not None and t - self.last_emit_t < HEARTBEAT_S:
            return None
        base = self.last_read or self.blank_read
        if base is None:
            return None  # no record shape known yet
        # Heartbeats never touch the tracker: island ids must survive across jobs.
        if empty or self.last_record is None:
            record = self.to_record(base, meta, [], None, self._vote_info(heartbeat=True), assign=False)
        else:
            record = copy.deepcopy(self.last_record)
            fresh = self.to_record(base, meta, [], None, None, assign=False)
            record.update(uid=fresh['uid'], seq=fresh['seq'], wall=fresh['wall'], source=fresh['source'])
            record['engine']['vote'] = dict(record['engine'].get('vote', {}), heartbeat=True)
        record['t_ms'] = dict(total=max(1000., self.last_read_ms), held=1)
        record['rate_hz'] = 1000. / record['t_ms']['total']
        self.last_emit_t = t
        return record

    def _vote_info(self, heartbeat=False):
        job = self.job or {}
        return dict(state=self.state, period=self.gate.period, read=len(job.get('reads', [])), of=self.cfg['reads'],
                    extra=self.recheck.extra if self.recheck else 0, cap=self.cfg['recheck']['cap'], heartbeat=heartbeat)

    def _record(self, meta, result, provisional):
        items = []
        for island in result['islands']:
            inst = dict(island['inst'])
            # The latest read's own held/provisional flags are replaced by the ones of the reads that gave the value.
            engine_count = {k: v for k, v in (inst.get('count') or {}).items() if k not in FRESHNESS}
            inst['count'] = dict(engine_count, value=island['count'], **island.get('engine_flags', {}))
            flags = dict(reads=list(island['reads']), n_seen=island['n_seen'])
            if island.get('null_reads'):
                flags['null_reads'] = island['null_reads']  # reads where the engine could not count this island
            if provisional:
                flags['warmup'] = True
            elif island['check'] in (True, 'open', 'unresolved'):
                flags.update(confirmed=False, check='unresolved' if island['check'] == 'unresolved' else 'open')
            elif island['check'] == 'resolved':
                flags['check'] = 'resolved'
            inst['vote'] = flags
            items.append(inst)
        items += [i for i in self.last_read['instances'] if not isinstance(i.get('count'), dict)]  # drawn, not counted
        count = dict(value=result['total'], kind='provisional' if provisional else 'vote', source='harness_vote',
                     frame_totals=list(result['frame_totals']), period=self.gate.period)
        nulls = sum(i.get('null_reads', 0) for i in result['islands'])
        if nulls:
            count['null_reads'] = nulls
            count['unknown_islands'] = sum(1 for i in result['islands'] if i['count'] is None)
        record = self.to_record(self.last_read, meta, items, count, self._vote_info())
        return self._emit(record, meta['capture_monotonic_us'] / 1e6)

    # --- reads ----------------------------------------------------------------------------------------------------
    def _read(self, frame, meta):
        started = time.monotonic()
        read = self.read_fn(frame, meta)  # RetryableEngineError propagates; the job keeps its reads
        self.last_read_ms = (time.monotonic() - started) * 1000
        self.last_read = read
        return dict(islands=islands_of(read['instances'], self.cfg), total=(read['raw'].get('count') or {}).get('value'))

    def _void(self, why):
        if self.job and self.state in ('READING', 'RECHECK'):
            self.stats['voided'] += 1
        self.job = self.final = self.recheck = None
        self.state = 'MOVING'
        self.last_record = None

    def _log_final(self, label):
        f = self.final
        checks = [k + 1 for k, i in enumerate(f['islands']) if i['check'] in (True, 'open', 'unresolved')]
        secs = self.clock() - self.job['t0'] if self.job else 0.
        self.log(f"engine vote {label} feed={self.feed} period={self.gate.period} total={f['total']} "
                 f"islands={','.join(str(i['count']) for i in f['islands'])} check={checks} "
                 f"reads={[i['reads'] for i in f['islands']]} secs={secs:.1f}")

    def step(self, frame, meta):
        t = meta['capture_monotonic_us'] / 1e6
        self.feed = meta.get('stream_id')
        if self._take_recount():
            return self.heartbeat(meta, empty=True)
        if self.gate.update(frame, t):  # the scene moved: void everything not yet final and drop the final
            self._void('moved')
            return self.heartbeat(meta, empty=True)
        if self.state == 'MOVING':
            if self.gate.moving:
                return self.heartbeat(meta, empty=True)
            self.job, self.state = dict(period=self.gate.period, reads=[], last_t=None, t0=self.clock()), 'READING'
        if self.state == 'READING':
            if self.job['reads'] and t - self.job['last_t'] < self.cfg['interval_s']:
                return self.heartbeat(meta)
            read = self._read(frame, meta)
            if self._take_recount():
                return self.heartbeat(meta, empty=True)
            if self.last_read.get('engine_swapped'):  # a different engine build answered: start the count again
                self.job = dict(period=self.gate.period, reads=[], last_t=None, t0=self.clock())
                self.stats['restarts'] += 1
                return self.heartbeat(meta, empty=True)
            self.job['reads'].append(read)
            self.job['last_t'] = t
            if len(self.job['reads']) < self.cfg['reads']:
                return self._record(meta, vote(self.job['reads'], self.cfg), provisional=True)
            self.final = vote(self.job['reads'], self.cfg)
            self.stats['finals'] += 1
            self.recheck = Recheck(self.final, self.cfg) if any(i['check'] for i in self.final['islands']) else None
            self.state = 'RECHECK' if self.recheck else 'HOLD'
            if self.recheck:
                self.stats['checks'] += 1
                self.recheck.last_t = t
            self._log_final('final')
            return self._record(meta, self.final, provisional=False)
        if self.state == 'RECHECK':
            if t - self.recheck.last_t < self.cfg['interval_s']:
                return self.heartbeat(meta)
            read = self._read(frame, meta)
            if self._take_recount():
                return self.heartbeat(meta, empty=True)
            outcome = 'restart' if self.last_read.get('engine_swapped') else self.recheck.add(read, t)
            if outcome == 'restart':
                self.stats['restarts'] += 1
                self.log(f'engine vote recheck feed={self.feed} period={self.gate.period} islands or engine changed: fresh count')
                self.job = dict(period=self.gate.period, reads=[], last_t=None, t0=self.clock())
                self.final = self.recheck = None
                self.state, self.last_record = 'READING', None
                return self.heartbeat(meta, empty=True)
            done = outcome in ('resolved', 'cap')
            if done:
                self.stats['resolved' if outcome == 'resolved' else 'unresolved'] += 1
                self._log_final(f'recheck {outcome} after {self.recheck.extra} extra read(s)')
                self.state = 'HOLD'
            record = self._record(meta, self.final, provisional=False)
            if done:
                self.recheck = None
            return record
        return self.heartbeat(meta)  # HOLD: no engine calls until the scene moves
