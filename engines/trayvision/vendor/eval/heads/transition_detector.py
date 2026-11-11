"""transition_detector.py — hand / re-stage (transition) detector for the continuous live feed, evaluated on the 10-27 full-session 1 fps replay
(1475 frames, SAM 3 tower maps, gate orientation). Mac CPU, offline, label-free features only (2026-10-28).
Reference: the app's OCC flag is 0 on every one of its 789 updates in app_updates_162751.csv, so it cannot be the reference. Instead:
  moving  = frame outside every still run in still_runs_162751.csv (53 runs, 733 of 1467 s; how those runs were made is not recorded here)
  window  = the still run holding a graded snapshot (t = snapshot clock - 16:27:51), with that state's truth
Per-frame features (from fullsession_1fps/ours/<frame>.json + labelmaps_raw/<frame>.png):
  n_isl, kept area, NO_RINGS, final; fg_d1 / fg_d2 = 1 - IoU of the SAM foreground with 1 / 2 frames back (1/4 res); area_jump;
  n_masks = SAM masks incl. small ones; max ori_spread, max n_enclosed (check features).
Detectors -> per-frame AUC / recall / precision vs moving, then plugged into the mode7 hold (live_loop --hold mode7: mode of last 7,
change at >= 4, +-1 needs all 7, history cleared on a transition) and scored per graded window: changed-in-window, window-mode exact /
+-1 / MAE, settle lag. Thresholds are chosen on states 1-28 and reported on 29-57 separately.
  python3 transition_detector.py   -> results/live_session_2026-10-27/fullsession_1fps/transition/{per_frame,per_window}.csv"""
import collections, json, os, sys, cv2, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "results", "live_session_2026-10-27"); FS = os.path.join(D, "fullsession_1fps")
OUT = os.path.join(FS, "transition"); os.makedirs(OUT, exist_ok=True); FGS = []

def load():
    P = pd.read_csv(os.path.join(FS, "ours", "per_frame.csv")); P["n"] = P.frame.str[-5:].astype(int); rows = []; prev = []
    for f in P.frame:
        j = json.load(open(os.path.join(FS, "ours", f + ".json"))); lm = json.load(open(os.path.join(FS, "labelmaps_raw", f + ".json")))
        lab = cv2.imread(os.path.join(FS, "labelmaps_raw", f + ".png"), cv2.IMREAD_UNCHANGED); fg = cv2.resize((lab > 0).astype(np.uint8), (480, 270), interpolation=cv2.INTER_NEAREST) > 0
        iou = lambda a, b: (a & b).sum() / max((a | b).sum(), 1)
        o = j.get("orientation") or []
        rows.append(dict(frame=f, area=sum(x.get("area", 0) for x in j.get("islands", [])), n_masks=len(lm.get("masks", [])),
                         fg_d1=1 - iou(fg, prev[-1]) if prev else 0.0, fg_d2=1 - iou(fg, prev[-2]) if len(prev) > 1 else 0.0,
                         spread=max([x.get("ori_spread") or 0 for x in o], default=0), enc=max([x.get("n_enclosed") or 0 for x in o], default=0)))
        prev = (prev + [fg])[-2:]; FGS.append(cv2.resize(fg.astype(np.uint8), (240, 135), interpolation=cv2.INTER_NEAREST) > 0)
    F = P.merge(pd.DataFrame(rows), on="frame"); F["no_rings"] = F["flags"].str.contains("NO_RINGS")
    F["area_jump"] = (F.area.diff().abs() / F.area.shift().replace(0, np.nan)).fillna(0); F["isl_change"] = F.islands_kept.diff().fillna(0) != 0
    return F

def mark(F, off):
    R = pd.read_csv(os.path.join(D, "still_runs_162751.csv")); t = F.n - off
    F["still"] = np.zeros(len(F), bool)
    for _, r in R.iterrows(): F.loc[(t >= r.t0) & (t <= r.t1), "still"] = True
    F["moving"] = ~F.still; return F

def hold(final, trans):
    shown, hist, out = None, [], []
    for v, tr in zip(final, trans):
        if tr: hist = []
        else:
            hist.append(v); del hist[:-7]; m, c = collections.Counter(hist).most_common(1)[0]
            if shown is None: shown = m
            elif c >= 4 and m != shown and not (abs(m - shown) <= 1 and c < 7): shown = m
        if shown is None: shown = v
        out.append(shown)
    return np.array(out)

def hold_scene(final, moving, fgs, scene_t):
    """mode7, but FREEZE (show the held value, add nothing) while a frame is moving, and when motion ends clear the history only if the
    foreground differs from the last still frame before the motion by more than scene_t (1 - IoU): a hand that passes leaves the
    scene as it was, a re-stage does not."""
    shown, hist, out, ref, was = None, [], [], None, False
    for v, mv, fg in zip(final, moving, fgs):
        if mv:
            was = True; out.append(shown if shown is not None else v); continue
        if was and ref is not None and 1 - (fg & ref).sum() / max((fg | ref).sum(), 1) > scene_t: hist = []
        was = False; ref = fg; hist.append(v); del hist[:-7]; m, c = collections.Counter(hist).most_common(1)[0]
        if shown is None: shown = m
        elif c >= 4 and m != shown and not (abs(m - shown) <= 1 and (c < 7 and len(hist) == 7 or c < len(hist))): shown = m
        out.append(shown)
    return np.array(out)

def windows(F, off):
    G = pd.read_csv(os.path.join(D, "INTERNAL_ours_vs_app_2026-10-27.csv"), dtype={"snapshot": str}); R = pd.read_csv(os.path.join(D, "still_runs_162751.csv")); W = []
    for _, g in G.iterrows():
        hh, mm, ss = int(g.snapshot[9:11]), int(g.snapshot[11:13]), int(g.snapshot[13:15]); ts = (hh * 3600 + mm * 60 + ss) - (16 * 3600 + 27 * 60 + 51)
        r = R[(R.t0 - 2 <= ts) & (R.t1 + 2 >= ts)]
        if len(r): r = r.iloc[0]; W.append(dict(state=int(g.state), truth=float(g.truth), t0=r.t0, t1=r.t1, ts=ts))
    W = pd.DataFrame(W); W["idx"] = [np.where((F.n - off >= w.t0) & (F.n - off <= w.t1))[0] for _, w in W.iterrows()]; return W

def windows_master(F):
    """master's rule (claudetools-e9, 2026-10-28): window = t_file +- dur_s/2 (states_162751 + states_extra_162751), frame t = n - 0.5,
    trimmed 1 s at each edge (untrimmed if that empties it)."""
    S = pd.concat([pd.read_csv(os.path.join(D, f)) for f in ("states_162751.csv", "states_extra_162751.csv")]); G = pd.read_csv(os.path.join(D, "INTERNAL_ours_vs_app_2026-10-27.csv"))
    S = S[["state", "t_file", "dur_s"]].merge(G[["state", "truth"]], on="state"); t = F.n.values - 0.5; W = []
    for _, r in S.sort_values("state").iterrows():
        a, b = r.t_file - r.dur_s / 2, r.t_file + r.dur_s / 2; ix = np.where((t >= a + 1) & (t <= b - 1))[0]
        if len(ix) == 0: ix = np.where((t >= a) & (t <= b))[0]
        W.append(dict(state=int(r.state), truth=float(r.truth), t0=a, t1=b, idx=ix))
    return pd.DataFrame(W)

def score_hold(F, W, trans, s=None):
    s = hold(F.final.values, trans) if s is None else s; rows = []
    for _, w in W.iterrows():
        v = s[w.idx]
        if len(v) == 0: continue
        mode = collections.Counter(v).most_common(1)[0][0]; settled = v[-1]
        rows.append(dict(state=w.state, truth=w.truth, mode=mode, changed=len(set(v)) > 1, lag=float(np.mean(v != settled)), n=len(v)))
    return pd.DataFrame(rows), s

def summ(X):
    d = X["mode"] - X.truth
    return f"changed {int(X.changed.sum()):2d}/{len(X)} · exact {np.mean(d == 0):4.0%} · ±1 {np.mean(abs(d) <= 1):4.0%} · MAE {np.mean(abs(d)):.2f} · off-settled {X.lag.mean():4.0%}"

if __name__ == "__main__":
    F = load()
    best = max((-1.0, -0.5, 0.0, 0.5, 1.0, 1.5), key=lambda o: roc_auc_score(mark(F.copy(), o).moving, F.fg_d1)); F = mark(F, best)
    print(f"frame time = n - {best} (chosen by fg_d1 AUC vs still runs); moving frames {F.moving.sum()}/{len(F)}")
    for c in ("fg_d1", "fg_d2", "area_jump", "n_masks", "islands_kept", "spread", "enc", "isl_change", "no_rings"):
        print(f"  AUC moving  {c:12s} {roc_auc_score(F.moving, F[c].astype(float)):.2f}")
    W = windows_master(F) if "--master-windows" in sys.argv else windows(F, best); half = W.state <= 28; print(f"graded windows matched to a still run: {len(W)}/57 (states <=28: {half.sum()}, >28: {(~half).sum()})")
    master = (F.isl_change | (F.no_rings & (F.final > 2 * F.shown.shift().fillna(0)))).values
    cands = {"none (mode7, no freeze)": np.zeros(len(F), bool), "master: isl change | NO_RINGS jump": master, "area_jump > 0.25": (F.area_jump > 0.25).values}
    for t in (0.03, 0.05, 0.08, 0.12, 0.2):
        cands[f"fg_d1 > {t}"] = (F.fg_d1 > t).values; cands[f"fg_d1 > {t} | master"] = (F.fg_d1 > t).values | master
        cands[f"max(fg_d1,fg_d2) > {t}"] = (np.maximum(F.fg_d1, F.fg_d2) > t).values
    rows = []
    series = {}
    for mt in (0.05, 0.08, 0.12, 0.2):
        for st_ in (0.10, 0.2, 0.3, 0.5):
            mv = (F.fg_d1 > mt).values; nm = f"freeze fg_d1>{mt}, clear if scene>{st_}"; cands[nm] = mv; series[nm] = hold_scene(F.final.values, mv, FGS, st_)
    for nm, tr in cands.items():
        X, _ = score_hold(F, W, tr, series.get(nm)); rec = (tr & F.moving).sum() / F.moving.sum(); prec = (tr & F.moving).sum() / max(tr.sum(), 1)
        a, b = X[X.state <= 28], X[X.state > 28]; rows.append(dict(detector=nm, recall=round(rec, 3), precision=round(prec, 3), fires=int(tr.sum()), changed_a=int(a.changed.sum()), changed_b=int(b.changed.sum()),
                     exact_a=round(float(np.mean(a["mode"] == a.truth)), 3), exact_b=round(float(np.mean(b["mode"] == b.truth)), 3), mae_a=round(float(np.mean(abs(a["mode"] - a.truth))), 2), mae_b=round(float(np.mean(abs(b["mode"] - b.truth))), 2),
                     lag_a=round(a.lag.mean(), 3), lag_b=round(b.lag.mean(), 3)))
        print(f"{nm:34s} fires {tr.sum():4d} recall {rec:4.0%} prec {prec:4.0%} | 1-28: {summ(a)} | 29-57: {summ(b)} | all: {summ(X)}")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "per_detector" + ("_masterwin" if "--master-windows" in sys.argv else "") + ".csv"), index=False)
    Wm = W[W.state == 21]
    if len(Wm):
        ix = Wm.iloc[0].idx; print("S21 window", Wm.iloc[0].t0, Wm.iloc[0].t1, "truth", Wm.iloc[0].truth); print(F.iloc[ix][["frame", "final", "shown", "islands_kept", "flags", "fg_d1", "moving"]].to_string(index=False))
        for nm in ("none (mode7, no freeze)", "master: isl change | NO_RINGS jump", "freeze fg_d1>0.2, clear if scene>0.5", "freeze fg_d1>0.12, clear if scene>0.5"):
            sr = series.get(nm); sr = hold(F.final.values, cands[nm]) if sr is None else sr; print(f"  {nm:40s} S21 shown: {list(sr[ix])}")
    hy = F.shown.values; Xh = pd.DataFrame([dict(state=w.state, truth=w.truth, mode=collections.Counter(hy[w.idx]).most_common(1)[0][0], changed=len(set(hy[w.idx])) > 1, lag=float(np.mean(hy[w.idx] != hy[w.idx][-1]))) for _, w in W.iterrows() if len(w.idx)])
    print(f"{'hyst2 (shown column of the replay)':34s} | all: {summ(Xh)}")
    F.drop(columns=[]).to_csv(os.path.join(OUT, "per_frame.csv"), index=False)
