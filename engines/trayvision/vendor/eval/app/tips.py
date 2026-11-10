"""tips.py - the H116 all-tips head (s42 @0.27) for the live app, H155 (2026-10-31). Doubt flag + size rule; never blocks counting.
TipLane: one persistent hinge_server.py process with the tip delta, one worker thread. A read of a count asks for tips on each island at
est >= --tip-min-est; the crop is the one live_loop already gave the hinge head (--save-crops, lossless), rotated 180 for THIS head only when
the read's mean YOLO tip y (conf >= 0.25) sits in the upper half of the crop (H149; --normalise is not involved), then JPEG q95 as the heads get.
Any failure (no crop, server dead, error line, timeout) marks that crop failed, and the count stays today's.
apply_tips: vote each island's tips across reads (same centre match as vote.py), set the CHECK, run the size rule. H155 rule "tips": 9 <= est < 13 -> tips.
H158 rule "x" (default): 5 <= est < 13 -> median(new hinge, tips, today's estimate); a second TipLane runs the h152a s42 hinge @0.40 on the same tips-down crop, count = boxes as H157 scored it (no dedup).
Under x, an island whose head reads failed or are still out at the final keeps today's count."""
import json, os, queue, subprocess, threading, time
import cv2, numpy as np
from vote import MATCH, island_read, mode_or_median

HEADS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "heads"))
DELTA = os.path.join(HEADS, "results", "h116_tip_type_colsr_2026-10-30", "deltas", "h116_tip_combined_s42_delta_e11.pth")
PROMPT = "pointed jaw tip at the end of a surgical clamp"
APY = os.environ.get("HM_COLSR_PY", "/Applications/HolomedStackCounter.app/Contents/Resources/python/bin/python3")   # Thor port: env override
TIP_CLASS, TIP_CONF = 5, 0.25   # YOLO landmark tip, H111 / H149 rule
BAND = (9, 13)                  # size rule band on today's island estimate; 13+ keeps today's rule
BAND_X = (5, 13)                # H158 rule x, same reading of the band
BAND_H = (3, 13)                # 0.4.2f hinge rule: new hinge alone at est 3-12 (old count 1-2: hinge weaker on single tools)
BAND_ALL = (1, float("inf"))    # 0.5.0 default: NoScale alone at EVERY size (H218 offline: 80.9 % / 0.29 vs 78.9 % / 0.33 for BAND_H on rig_cam102, 5 better / 1 worse, never worse on live_1105); --hinge-band 3,13 restores BAND_H
DISAGREE = 2                    # H158 CHECK: new hinge and tips this far apart
HINGE_DELTA = os.path.join(HEADS, "app_deltas", "h159a_s43_delta_e11.pth")
HINGE_DELTA = os.environ.get("TV_HINGE_DELTA") or HINGE_DELTA   # 11-05: replay variants (Hinge Clean, NoScale, FullBox) without editing the app; live default unchanged   # H172 winner over h152a s42 on all clean replay crops; h152a stays in app_deltas
HINGE_PROMPT = "narrow hinge junction where two shanks converge with dark seams, sometimes with a small etched square code"


def iou(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return i / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def dedup(boxes, thr):
    """prefill_best / H145: boxes >= thr, highest score first, IoU > 0.5 dropped."""
    k = []
    for b in sorted(boxes, key=lambda b: -b[4]):
        if b[4] >= thr and not any(iou(b, o) > 0.5 for o in k): k.append(b)
    return k


def tips_up(lm_boxes, crop_h):
    ys = [(b[1][1] + b[1][3]) / 2 for b in (lm_boxes or []) if int(b[0]) == TIP_CLASS and b[2] >= TIP_CONF]
    return bool(ys) and float(np.mean(ys)) < 0.5 * crop_h


class TipLane(threading.Thread):
    def __init__(self, run_dir, thr, timeout, device, threads, log, restart_s=30.0, load_timeout=120.0, label="tip", key="tip", delta=DELTA, prompt=PROMPT, jsonl="tips.jsonl", jpg_suffix="", raw_count=False):
        super().__init__(daemon=True)
        self.dir = run_dir; self.thr = thr; self.timeout = timeout; self.device = device; self.threads = threads; self.log = log
        self.restart_s = restart_s; self.load_timeout = load_timeout; self.label = label; self.key = key; self.delta = delta; self.prompt = prompt; self.jpg_suffix = jpg_suffix; self.raw_count = raw_count
        self.q = queue.Queue(); self.lock = threading.Lock(); self.p = None; self.lines = None; self.state = "loading"; self.t_start = 0.0
        self.quit = False; self.done = 0; self.failed = 0; self.last_secs = None; self.fh = open(os.path.join(run_dir, jsonl), "a")

    def _note(self, rec):
        with self.lock: self.fh.write(json.dumps(rec) + "\n"); self.fh.flush()

    def _set(self, state, why=""):
        if state != self.state:
            self.log(f"{self.label} head {state}" + (f" ({why})" if why else "") + (": counts stay today's until it is back" if state == "down" else ""))
        self.state = state

    def _kill(self):
        p, self.p = self.p, None
        if p is None: return
        try: p.kill(); p.wait(timeout=5)
        except Exception: pass

    def _start(self):
        self.t_start = time.time(); self._kill(); self.state = "loading"
        env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS=str(self.threads))
        try:
            p = subprocess.Popen([APY, os.path.join(HEADS, "hinge_server.py"), "--delta", self.delta, "--thr", str(self.thr), "--device", self.device, "--prompt", self.prompt],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env, cwd=HEADS)
        except Exception as e:
            self._set("down", f"cannot start: {e}"); return
        self.p = p; self.lines = queue.Queue()
        def pump(out, q):
            for l in out: q.put(l)
            q.put(None)   # EOF: a killed server is seen at once, not at the timeout
        threading.Thread(target=pump, args=(p.stdout, self.lines), daemon=True).start()
        t0 = time.time()
        while time.time() - t0 < self.load_timeout and not self.quit:
            try: l = self.lines.get(timeout=0.5)
            except queue.Empty: continue
            if l is None: break
            if l.startswith("{") and json.loads(l).get("ready"):
                self.state = "ready"; self.log(f"{self.label} head ready ({time.time() - t0:.1f} s, {self.device})"); return
        self._kill(); self._set("down", "did not load")

    def submit(self, job, ri, stem, j, lm_boxes, crops_dir):
        with self.lock: job[f"{self.key}_pending"] = job.get(f"{self.key}_pending", 0) + 1
        self.q.put(dict(job=job, ri=ri, stem=stem, j=j, lm=lm_boxes, png=os.path.join(crops_dir, f"{stem}_i{j}.png"), t=time.time()))

    def _finish(self, req, n=None, boxes=None, flip=None, secs=None, err=None):
        job = req["job"]
        with self.lock:
            job.setdefault(f"{self.key}_res", {})[(req["ri"], req["j"])] = dict(n=n, err=err, secs=secs); job[f"{self.key}_pending"] -= 1
            job[f"{self.key}_secs"] = round(job.get(f"{self.key}_secs", 0.0) + (secs or 0.0), 2)
            self.done += 1; self.failed += err is not None
            if secs is not None: self.last_secs = secs
        self._note(dict(frame=req["stem"], island=req["j"], tips=n, flip=flip, secs=secs, err=err, boxes=boxes, wall=time.time()))

    def _one(self, req):
        if self.state == "ready" and (self.p is None or self.p.poll() is not None): self._kill(); self._set("down", "server exited")   # found dead between crops
        if self.state != "ready": return self._finish(req, err=f"head {self.state}")
        if time.time() - req["t"] > self.timeout * 3: return self._finish(req, err="stale")
        im = cv2.imread(req["png"])
        if im is None: return self._finish(req, err="no crop")
        flip = tips_up(req["lm"], im.shape[0]); fp = req["png"][:-4] + self.jpg_suffix + ".jpg"
        cv2.imwrite(fp, cv2.rotate(im, cv2.ROTATE_180) if flip else im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        t0 = time.time()
        try:
            self.p.stdin.write(fp + "\n"); self.p.stdin.flush(); l = self.lines.get(timeout=self.timeout)
            while l is not None and not l.startswith("{"): l = self.lines.get(timeout=self.timeout)   # stray library output
        except queue.Empty:
            self._kill(); self._set("down", f"no answer in {self.timeout:g} s"); return self._finish(req, flip=flip, err="timeout")
        except Exception as e:
            self._kill(); self._set("down", str(e)[:80]); return self._finish(req, flip=flip, err="pipe")
        if l is None:
            self._kill(); self._set("down", "server exited"); return self._finish(req, flip=flip, err="exited")
        r = json.loads(l)
        if "boxes" not in r: return self._finish(req, flip=flip, secs=round(time.time() - t0, 2), err=str(r.get("error"))[:120])
        k = r["boxes"] if self.raw_count else dedup(r["boxes"], self.thr); self._finish(req, n=len(k), boxes=k, flip=flip, secs=round(time.time() - t0, 2))

    def run(self):
        self._start()
        while not self.quit:
            if self.state == "ready" and (self.p is None or self.p.poll() is not None): self._kill(); self._set("down", "server exited")
            if self.state == "down" and time.time() - self.t_start >= self.restart_s: self._start()
            try: req = self.q.get(timeout=0.2)
            except queue.Empty: continue
            try: self._one(req)
            except Exception as e: self._finish(req, err=f"{type(e).__name__}: {e}"[:120])
        self._kill()

    def stop(self):
        self.quit = True
        try:
            if self.p: self.p.stdin.close()
        except Exception: pass
        self.join(timeout=5); self._kill()


def est_today(s, e, n_real):
    """Today's estimate of an island: with one real island, the shown total (rule + lean included); else its voted read, hinge if the rule fired on it, lean lift."""
    if n_real == 1: return int(s["total"])
    v = int(e["count"]) if "reads" in e else island_read(e)
    if s.get("rule") and e.get("rule_hinge"): v = int(e["hinge"])
    if e.get("lean_ratchet"): v = int(e["lean_ratchet"]["new"])
    return v


def apply_tips(s, reads, res, size_rule, min_est, hx=None, asked=None, final=True, band=None):
    """Per-island tips, CHECK and size rule on the summary s. The old check / flags stay in s untouched (logged); the page reads check_shown.
    Rule x also takes hx (new hinge results) and asked (reads sent to the heads). A failed read, or at the final one still out, drops that island to today's count."""
    real = [e for e in s.get("islands", []) if not e.get("other")]; before = int(s["total"]); lift = 0; fired = []; missing = 0; rule_x = size_rule in ("x", "hinge"); hx = hx or {}; asked = asked or set()
    band = band or BAND_H
    for e in s.get("islands", []): e["check_shown"] = False; e["read_disagree"] = False
    ests = [est_today(s, e, len(real)) for e in real]
    for e, est in zip(real, ests):
        v = []; vh = []; bad = 0
        for ri, r in enumerate(reads):
            c = [(max(abs(x["cx"] - e["cx"]), abs(x["cy"] - e["cy"])), x) for x in r["islands"] if not x.get("other")]; c = [q for q in c if q[0] < MATCH]
            if c:
                k = (ri, min(c, key=lambda q: q[0])[1].get("j")); t = res.get(k); h = hx.get(k)
                if t and t.get("n") is not None: v.append(t["n"])
                if h and h.get("n") is not None: vh.append(h["n"])
                if rule_x: bad += sum((q is not None and q.get("n") is None) or (final and q is None and k in asked) for q in ((t, h) if size_rule == "x" else (h,)))   # 0.5.0: under "hinge" only the hinge read decides (the tip lane is optional and never blocks)
        tips = mode_or_median(v); hinge2 = mode_or_median(vh); new = est
        e.update(tips=tips, tip_reads=v, est_today=est)
        if e.get("nm_other"):   # 0.5.0 namer-first: the namer called this island non-forceps on its reads, the hinge was skipped -> counts 1 (Sean), never "missing"
            e.update(hinge_new=None, hinge_new_reads=vh, heads_failed=0, unsure=False, count_shown=1, tip_flag=False, flag_apart=False, flag_tips_over=False, tip_flag_today=False)
            if 1 != est: fired.append(dict(est=est, tips=tips, hinge_new=None, new=1, why="non-forceps")); lift += 1 - est
            continue
        if rule_x:
            usable = (hinge2 is not None and not bad) if size_rule == "hinge" else (tips is not None and hinge2 is not None and not bad)
            e.update(hinge_new=hinge2, hinge_new_reads=vh, heads_failed=bad, unsure=bool(size_rule == "hinge" and len(vh) > 1 and max(vh) - min(vh) >= 2 and band[0] <= est < band[1]))   # 0.4.2d
            e["read_disagree"] = bool(size_rule == "hinge" and len(vh) > 1 and len(set(vh)) > 1)   # 0.5.0 display rule (Sean): ANY difference between this island's reads flags it
            missing += est >= min_est and not usable
            if usable and size_rule == "hinge" and band[0] <= est < band[1]: new = int(hinge2)
            elif usable and size_rule == "x" and BAND_X[0] <= est < BAND_X[1]: new = int(np.median([hinge2, tips, est]))   # 0.4.2c hinge: new hinge alone at est 5-12
            if size_rule == "hinge" and new < 1: new = 1; e["floor_1"] = True   # 0.5.0 (11-06 gate): an island is always at least one tool. A forceps-named island with 0 hinges read 0 (sku single forceps; Sean's review crop 156, a retractor). Gate replay: fixes that 1 tray, changes 0 of the other 140
            over = tips is not None and est >= min_est and tips > new; apart = tips is not None and hinge2 is not None and est >= min_est and abs(hinge2 - tips) >= DISAGREE
            e["tip_flag_today"] = tips is not None and est >= min_est and tips > est
            e["tip_flag"] = over; e["flag_tips_over"] = over; e["flag_apart"] = apart; e["check_shown"] = over or apart or e["read_disagree"]
        elif tips is None:
            missing += est >= min_est
        else:
            if size_rule == "tips" and BAND[0] <= est < BAND[1]: new = int(tips)
            e["tip_flag_today"] = est >= min_est and tips > est      # H145 / H154 flag, on today's count
            e["check_shown"] = e["tip_flag"] = est >= min_est and tips > new   # what the operator sees: tips above the count on the page
        e["count_shown"] = new
        if new != est: fired.append(dict(est=est, tips=tips, hinge_new=hinge2, new=new)); lift += new - est
    s.update(count_today=before, tips_total=sum(e["tips"] for e in real if e.get("tips") is not None), tips_missing=missing, check_shown=any(e.get("check_shown") for e in real),
             size_rule=(dict(rule=size_rule, fired=fired, before=before, after=before + lift) if fired else None), total=before + lift)
    if size_rule == "hinge": s["total"] = int(sum(e["count_shown"] for e in real)); s["unsure"] = any(e.get("unsure") for e in real)   # 0.4.2c: tray total = sum of island counts, so the page adds up
    if rule_x: s["hinge_new_total"] = sum(e["hinge_new"] for e in real if e.get("hinge_new") is not None)
    return s
