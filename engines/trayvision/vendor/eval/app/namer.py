"""H215 island namer in the app (2026-11-06, Sean): every SAM 3 island is ONE kind of tool. Forceps -> today's landmark count; any other tool
-> counts 1 and is named in the tool list ("3 forceps 2 forks is 5 total"). Lane = one persistent namer_server.py process (frozen DINOv3-L + LR),
same restart / timeout / never-raise behaviour as the tip lane. The rule runs LAST in emit(); any failure or missing answer leaves the count
as today's. Guard (stated before use): an island the counter reads >= 5 is never collapsed to 1 (real other-tool islands read 0-4 on 11-03);
it keeps its count and shows CHECK with the namer's call."""
import os, sys, json, time, queue, subprocess, collections
from tips import TipLane, MATCH
HERE = os.path.dirname(os.path.abspath(__file__)); GUARD = 5
NICE = dict(forceps="forceps", scissors="scissors", tweezers="tweezers", retractor="retractor", suction="suction", scalpel_handle="scalpel handle", suction_accessory="suction accessory",
            fork="fork", self_retainer="self-retaining retractor")   # 11-06: H219 classes (namer_model_h219.npz via NAMER_NPZ)

class NamerLane(TipLane):
    def __init__(self, run_dir, timeout, threads, log):
        super().__init__(run_dir, 0.5, timeout, "cpu", threads, log, label="namer", key="nm", jsonl="namer.jsonl")
    def _start(self):
        self.t_start = time.time(); self._kill(); self.state = "loading"
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS=str(self.threads), NAMER_THREADS=str(self.threads))
        try: p = subprocess.Popen([sys.executable, os.path.join(HERE, "namer_server.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env, cwd=HERE)
        except Exception as e: self._set("down", f"cannot start: {e}"); return
        self.p = p; self.lines = queue.Queue()
        import threading
        def pump(out, q):
            for l in out: q.put(l)
            q.put(None)
        threading.Thread(target=pump, args=(p.stdout, self.lines), daemon=True).start()
        t0 = time.time()
        while time.time() - t0 < self.load_timeout and not self.quit:
            try: l = self.lines.get(timeout=0.5)
            except queue.Empty: continue
            if l is None: break
            if l.startswith("{") and json.loads(l).get("ready"): self.state = "ready"; self.log(f"namer ready ({time.time() - t0:.1f} s)"); return
        self._kill(); self._set("down", "did not load")
    def _finish(self, req, r=None, secs=None, err=None, **_):
        job = req["job"]
        with self.lock:
            job.setdefault("nm_res", {})[(req["ri"], req["j"])] = dict(cls=(r or {}).get("cls"), p=(r or {}).get("p_forceps"), model=(r or {}).get("model"), sim=(r or {}).get("sim"), err=err)
            job["nm_pending"] -= 1; job["nm_secs"] = round(job.get("nm_secs", 0.0) + (secs or 0.0), 2); self.done += 1; self.failed += err is not None
            if secs is not None: self.last_secs = secs
        self._note(dict(frame=req["stem"], island=req["j"], res=r, secs=secs, err=err, wall=time.time()))
    def _one(self, req):
        if self.state == "ready" and (self.p is None or self.p.poll() is not None): self._kill(); self._set("down", "server exited")
        if self.state != "ready": return self._finish(req, err=f"namer {self.state}")
        if time.time() - req["t"] > self.timeout * 3: return self._finish(req, err="stale")
        if not os.path.exists(req["png"]): return self._finish(req, err="no crop")
        t0 = time.time()
        try:
            self.p.stdin.write(req["png"] + "\n"); self.p.stdin.flush(); l = self.lines.get(timeout=self.timeout)
            while l is not None and not l.startswith("{"): l = self.lines.get(timeout=self.timeout)
        except queue.Empty: self._kill(); self._set("down", f"no answer in {self.timeout:g} s"); return self._finish(req, err="timeout")
        except Exception as e: self._kill(); self._set("down", str(e)[:80]); return self._finish(req, err="pipe")
        if l is None: self._kill(); self._set("down", "server exited"); return self._finish(req, err="exited")
        r = json.loads(l)
        if "cls" not in r: return self._finish(req, secs=round(time.time() - t0, 2), err=str(r.get("error"))[:120])
        self._finish(req, r=r, secs=round(time.time() - t0, 2))

def apply_namer(s, reads, res):
    """Per shown island: majority namer call over the reads (tie -> forceps). Other tool -> count 1 (unless the counter reads >= GUARD: keep + CHECK).
    Adds e['tool'], e['tool_model'], s['tools'] (list for the page), s['namer'] (before/after). Missing answers leave the island as it is."""
    before = int(s["total"]); delta = 0; other = []
    for e in s.get("islands", []):
        calls = []
        for ri, r in enumerate(reads):
            c = [(max(abs(x["cx"] - e["cx"]), abs(x["cy"] - e["cy"])), x) for x in r.get("islands", [])]; c = [q for q in c if q[0] < MATCH]
            if c:
                v = res.get((ri, min(c, key=lambda q: q[0])[1].get("j")))
                if v and v.get("cls"): calls.append(v)
        if not calls: e["tool"] = None; continue
        n = collections.Counter(v["cls"] for v in calls); top, k = n.most_common(1)[0]
        cls = top if (top == "forceps" or k > len(calls) / 2) else "forceps"
        e["tool"] = cls; e["tool_p"] = round(sum(v["p"] or 0 for v in calls) / len(calls), 3); e["tool_calls"] = [v["cls"] for v in calls]
        if cls == "forceps": continue
        mdl = collections.Counter(v["model"] for v in calls if v.get("model")).most_common(1); e["tool_model"] = mdl[0][0].replace("_", " ") if mdl else None
        prior = int(e["count_shown"]) if e.get("count_shown") is not None else int(round(float(e.get("count", 0))))
        if prior >= GUARD: e["namer_check"] = True; e["check_shown"] = True; continue
        e["count_before_namer"] = prior; e["count_shown"] = 1; delta += 1 - prior; other.append(e)
    if any(e.get("namer_check") for e in s.get("islands", [])): s["check_shown"] = True
    s["total"] = before + delta
    if other or delta: s["namer"] = dict(before=before, after=s["total"], other=len(other))
    tl = collections.Counter()
    for e in s.get("islands", []):
        if e.get("tool") not in (None, "forceps") and not e.get("namer_check"): tl[NICE.get(e["tool"], e["tool"])] += 1
    s["tools"] = ([dict(name="forceps", n=s["total"] - sum(tl.values()))] if s["total"] - sum(tl.values()) > 0 else []) + [dict(name=k, n=v) for k, v in tl.most_common()]
    return s
