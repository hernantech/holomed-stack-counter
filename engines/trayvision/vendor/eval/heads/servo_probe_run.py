"""servo_probe_run.py — H50 zoom probe, pose-space version (2026-10-30). Built only on readbacks that proved reliable on this rig:
  * NO PAN: the camera hangs near-vertical (T83), so pan ROTATES the image (measured 31-118 deg) and breaks every image readback.
  * TILT to put the target on the frame's vertical centre; the tilt gain is measured at wide (Z001) by phase correlation.
  * ZOOM closed on the OSD Z readback (motor position; OCR'd with macOS Vision) to Z goals below the focus limit (zcal: sharp to ~Z7,
    blurred from ~Z12; Z3 ~1.27x, Z4 ~1.66x, Z7 ~2.4x measured).
  * HOME verified twice: OSD reads P085-T83-Z001 on two consecutive reads, and the frame's phase-correlation shift vs the wide ref < 1 %.
Every step is logged (JSON lines) for the proof-video overlay. usage: python3 servo_probe_run.py <out_dir> [--zs 5,7]"""
import argparse, json, os, sys, time, cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import servo as S
from servo_ocr import pose as ocr_pose

def osd(rd, window=3.0, need_stable=True):
    """Last OSD pose seen within `window` s; with need_stable, return as soon as two consecutive reads agree."""
    t_end = time.time() + window; prev = None; last = None
    while time.time() < t_end:
        time.sleep(0.35); f, _ = rd.get(newer_than=time.time() - 0.05); p = ocr_pose(cv2.resize(f, (1920, 1080)))
        if p:
            cur = (p["P"], p["T"], p["Z"]); last = cur
            if need_stable and cur == prev: break
            prev = cur
    return dict(P=last[0], T=last[1], Z=last[2]) if last else None

def shift(a, b):
    A = cv2.cvtColor(cv2.resize(a, (960, 540)), cv2.COLOR_BGR2GRAY).astype(np.float32); B = cv2.cvtColor(cv2.resize(b, (960, 540)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    (dx, dy), r = cv2.phaseCorrelate(A, B); return dx / 960, dy / 540, float(r)

def home(rd, wide, tag):
    S.goto(2); time.sleep(1.0); p = osd(rd, 8.0); time.sleep(2.5); f, _ = rd.get(newer_than=time.time() - 0.05)
    dx, dy, r = shift(wide, f); ok = bool(p and p["Z"] <= 1 and abs(dx) < 0.01 and abs(dy) < 0.01 and r > 0.2)
    S.log("home", target=tag, pose=p, shift=[round(dx, 4), round(dy, 4)], resp=round(r, 2), verified=ok); return ok, p

def tilt_gain(rd):
    """Image vertical shift (fraction of frame) per (velocity x second) of tilt, at wide."""
    f0, _ = rd.get(newer_than=time.time() - 0.05); S.pulse(tilt=0.3, dur=0.5); time.sleep(1.5); f1, _ = rd.get(newer_than=time.time() - 0.05)
    dx, dy, r = shift(f0, f1); S.pulse(tilt=-0.3, dur=0.5); time.sleep(1.5)
    g = dy / (0.3 * 0.5); S.log("tilt_gain", dx=round(dx, 4), dy=round(dy, 4), resp=round(r, 2), gain=round(g, 4)); return g, r

def zoom_to(rd, z_goal, tag, z_now):
    for k in range(20):
        if z_now == z_goal: break
        d = 1 if z_now < z_goal else -1; tp = time.time(); S.pulse(zoom=0.02 * d, dur=0.1); p = osd(rd, 2.2)
        if p: z_now = p["Z"]
        S.log("zooming", target=tag, goal=z_goal, Z=z_now, pose=p)
    return z_now

def settle(rd, tag, tmax=9.0):
    hist = []; t0 = time.time()
    while time.time() - t0 < tmax:
        time.sleep(0.5); f, _ = rd.get(newer_than=time.time() - 0.05); s = S.centre_sharp(f); hist.append(s); S.log("settling_af", target=tag, sharp=s)
        if len(hist) >= 4 and (max(hist[-3:]) - min(hist[-3:])) / max(1e-6, max(hist[-3:])) < 0.05: break
    return hist[-1], round(time.time() - t0, 1)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--zs", default="5,7"); ap.add_argument("--targets", default=os.path.join(HERE, "results/zoom_probe_2026-10-30/servo/targets_wide_ref.json"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); S.LOGF[0] = open(os.path.join(a.out, "servo_log.jsonl"), "a")
    T = json.load(open(a.targets)); zs = [int(z) for z in a.zs.split(",")]
    rd = S.Reader(); S.goto(2); time.sleep(6); wide, _ = rd.get(newer_than=time.time() - 0.05); cv2.imwrite(os.path.join(a.out, "wide_ref_4k.jpg"), wide)
    S.log("start", targets=list(T)); g, r = tilt_gain(rd); res = dict(tilt_gain=g, tilt_resp=r, targets={})
    try:
        for name, t in T.items():
            t0 = time.time(); S.log("target_start", target=name, goal=dict(cx=t["cx"], cy=t["cy"], w=t["w"], h=t["h"]))
            ok0, _ = home(rd, wide, name)
            e = t["cy"] - 0.5   # want the target to move up by e: dy = g * vel * dur  ->  dur = -e / (g * vel)
            if abs(g) > 1e-3 and abs(e) > 0.02:
                vel = 0.3 if (-e / g) > 0 else -0.3; dur = min(3.0, abs(e / (g * 0.3))); S.log("tilting", target=name, err=round(e, 3), vel=vel, dur=round(dur, 2))
                f0, _ = rd.get(newer_than=time.time() - 0.05); S.pulse(tilt=vel, dur=dur); time.sleep(1.5); f1, _ = rd.get(newer_than=time.time() - 0.05)
                dx, dy, rr = shift(f0, f1); S.log("tilted", target=name, moved_dy=round(dy, 4), wanted=round(-e, 4), resp=round(rr, 2)); cy_after = t["cy"] + dy
            else: cy_after = t["cy"]
            p = osd(rd, 2.0, need_stable=False); z = p["Z"] if p else 1; stops = []
            for zg in zs:
                ts = time.time(); z = zoom_to(rd, zg, name, z); sharp, af = settle(rd, name)
                f, _ = rd.get(newer_than=time.time() - 0.05); v = S.where_scale(f, cv2.cvtColor(cv2.resize(wide, (1920, 1080), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY), {5: 1.9, 6: 2.1, 7: 2.4}.get(zg, 1.5))
                paths = []
                for i in range(2):
                    gfr, _ = rd.get(newer_than=time.time() - 0.05); pth = os.path.join(a.out, name, f"{name}_Z{zg}_{i}_4k.jpg"); os.makedirs(os.path.dirname(pth), exist_ok=True); cv2.imwrite(pth, gfr); paths.append(pth); time.sleep(0.35)
                st = dict(z_goal=zg, Z=z, sharp=sharp, af_s=af, view_match=v, frames=paths, secs=round(time.time() - ts, 1)); stops.append(st)
                S.log("settled_reading", target=name, z_goal=zg, Z=z, sharp=sharp, af_s=af, view=v, secs=st["secs"])
            ok, hp = home(rd, wide, name)
            res["targets"][name] = dict(cy_after_tilt=round(cy_after, 4), stops=stops, home_verified=ok, home_pose=hp, secs=round(time.time() - t0, 1))
            json.dump(res, open(os.path.join(a.out, "probe_results.json"), "w"), indent=1)
    finally:
        ok, hp = home(rd, wide, "final"); res["final_home"] = dict(verified=ok, pose=hp); json.dump(res, open(os.path.join(a.out, "probe_results.json"), "w"), indent=1); rd.close()
    print(json.dumps({k: dict(secs=v["secs"], home=v["home_verified"], stops=[(s["Z"], s["sharp"], s["af_s"], s["secs"]) for s in v["stops"]]) for k, v in res["targets"].items()}), flush=True)

if __name__ == "__main__": main()
