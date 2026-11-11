"""fit_state_weights.py — per-state SOURCE WEIGHTS for the orientation gate instead of one source per state, leave-one-set-out (2026-10-28).
Brief: docs/BRIEF_state_weights_fit_2026-10-28.md.  Mac CPU only; reads live_loop / orientation_equations / readout_rule, never edits them.
  build   one row per readout-kept island (orientation_equations.kept_islands, exactly as live_loop): sources rings (CoLSR), heads (pool v1
          count), peaks_p (profile_count), peaks_top3 (tensor band count), state features (island_feats + check_feats + tensor coherence /
          spread), sensed state (orientation_equations.sense, read-only).  Sets: 1024 (97 snapshots), 1027 (57 states), fx (378 Round 6).
  fit     per state s: island estimate = sum_k w_sk * source_k, w >= 0, sum_k w_sk = 1; frame estimate = round(sum over islands).
          Loss on FRAME totals (multi-island truth is per frame), each training set weighted equally. Fitted by SLSQP (squared) and by LP (L1).
  python3 fit_state_weights.py build | fit [--draped] | sheet"""
import argparse, glob, json, os, re, sys, cv2, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from orientation_equations import sense, kept_islands, island_feats, check_feats, _heads
from readout_rule import frame_total
from tensor_chain_count import tensor_count
R = os.path.join(HERE, "results"); OUT = os.path.join(R, "state_weights_2026-10-28"); os.makedirs(OUT, exist_ok=True)
SOURCES = ["rings", "heads", "peaks_p", "peaks_top3"]
STATES = ["SMALL", "TUMBLED", "COMPACT", "FANNED", "DENSE", "LOOSE"]

def frames_1024():
    import orientation_features_v2 as V
    for day, snap, state, truth, plc, fp, masks, stacks in V.frames_1024():
        yield "1024", snap, truth, plc, fp, masks, stacks

def frames_1027():
    D = os.path.join(R, "live_session_2026-10-27"); T = pd.concat([pd.read_csv(os.path.join(D, f)) for f in ("states_162751.csv", "states_extra_162751.csv")])
    for _, r in T.sort_values("state").iterrows():
        stem = f"{r.snapshot}_cam102_raw"; q = os.path.join(D, "ours_sam3_orientation_v2/qq", stem)
        masks = [(cv2.imread(m, 0) > 0).astype(np.uint8) for m in sorted(glob.glob(os.path.join(q, "m_*.png")))]
        jp = os.path.join(q, stem + "_count.json")
        yield "1027", f"S{int(r.state)}_{r.snapshot}", float(r.truth_total), str(r.placement) if pd.notna(r.placement) else "", os.path.join(D, "frames", stem + ".png"), masks, (json.load(open(jp))["stacks"] if os.path.exists(jp) else [])

QQ_WH = (1920, 1080)

def frames_fx():
    """Round 6 frames + label maps are 3840x2160 but the qq JSONs (roi, area, viz.boxes) are in 1920x1080 — qq's own frame. Everything is
    brought to the qq frame (label map INTER_NEAREST, image INTER_AREA in build via read_img) so kept_islands' exact area join works.
    v1 of this file (and live_loop's fx run) mixed the two scales: the area join never matched and the nearest-centre fallback paired the
    main stack with the off-edge drape-corner object (264/411 islands) — fixed 2026-10-28 pm."""
    for jp in sorted(glob.glob(os.path.join(R, "fx_gate_2026-10-28/orientation/qq/fx*/fx*_count.json"))):
        stem = os.path.basename(jp)[:-len("_count.json")]; lab = cv2.imread(os.path.join(R, "fx_sam3_c03_labelmaps", stem + ".png"), cv2.IMREAD_UNCHANGED)
        if lab is not None and lab.shape[1] != QQ_WH[0]: lab = cv2.resize(lab, QQ_WH, interpolation=cv2.INTER_NEAREST)
        masks = [(lab == k).astype(np.uint8) for k in np.unique(lab) if k] if lab is not None else []
        yield "fx", stem, float(re.match(r"fx(\d+)_", stem).group(1)), "draped", os.path.join(R, "fx_frames", stem + ".jpg"), masks, json.load(open(jp))["stacks"]

def read_img(fp):
    img = cv2.imread(fp)
    return cv2.resize(img, QQ_WH, interpolation=cv2.INTER_AREA) if img.shape[1] > QQ_WH[0] else img

def build():
    isl, frs = [], []
    for gen in (frames_1024, frames_1027, frames_fx):
        for st, fr, truth, plc, fp, masks, stacks in gen():
            img = read_img(fp); gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); H, W = gray.shape
            ro_total, kept = frame_total(stacks, 3000, 0.08, W, H); gate = 0; n = 0
            for k, (x, mk) in enumerate(kept_islands(masks, stacks, W, H), 1):
                mk = mk.astype(np.uint8); f = island_feats(gray, mk, [x])
                if f is None: continue
                state, c, _ = sense(f); gate += c; n += 1; tc = tensor_count(gray, mk) or {}; ck = check_feats(gray, mk)
                ys, xs = np.where(mk)
                isl.append(dict(set=st, frame=fr, truth=truth, island=k, state=state, gate_count=c, rings=f["rings"], heads=_heads(f["heads"]), peaks_p=f["peaks_p"],
                                peaks_top3=tc.get("peaks_top3"), area=int(mk.sum()), solidity=f["solidity"], aspect=f["aspect"], strength=f["strength"],
                                coherence=ck["coherence"], spread=ck["ori_spread"], n_enclosed=ck["n_enclosed"], t_coherence=tc.get("coherence"), t_spread=tc.get("spread"),
                                t_strength=tc.get("strength"), cx=round(float(xs.mean())), cy=round(float(ys.mean()))))
            if n and gate == 0 and ro_total > 0: gate = ro_total            # live_loop: never show 0 for a non-empty tray
            frs.append(dict(set=st, frame=fr, truth=truth, placement=plc, path=fp, readout=ro_total, gate=gate, n_isl=n, pool=sum((x.get("count") or 0) for x in stacks
                            if x.get("area", 0) >= 3000 and 0.08 * W <= (x["roi"][0] + x["roi"][2]) / 2 <= 0.92 * W and 0.08 * H <= (x["roi"][1] + x["roi"][3]) / 2 <= 0.92 * H)))
            print(st, fr, truth, ro_total, gate, flush=True)
    I = pd.DataFrame(isl); F = pd.DataFrame(frs)
    I.to_csv(os.path.join(OUT, "islands.csv"), index=False); F.to_csv(os.path.join(OUT, "frames.csv"), index=False)

def extra_feats(img, mk, x):
    """2nd drape cues (2026-10-28 pm): PCA length; ring_w = median width of CoLSR ring boxes (score > 0.40) whose centre lies in the
    19-px-dilated mask; len_ratio = length / ring_w; colour (Lab, OpenCV 0-255) of the drape UNDER the island = convex hull minus mask
    (towel roll seen between tools) and of a 41-px band OUTSIDE the hull; chroma = |(a, b) - 128|; blue = 128 - b (tray/drape blue > 0)."""
    H, W = mk.shape; ys, xs = np.where(mk); pts = np.stack([xs, ys], 1).astype(np.float32); c = pts.mean(0); _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    length = float(np.ptp((pts - c) @ vt[0])); dm = cv2.dilate(mk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    bx = [b for b in (x.get("viz") or {}).get("boxes", []) if b[4] > 0.40 and dm[min(max(int((b[1] + b[3]) / 2), 0), H - 1), min(max(int((b[0] + b[2]) / 2), 0), W - 1)]]
    ring_w = float(np.median([max(b[2] - b[0], b[3] - b[1]) for b in bx])) if bx else np.nan
    cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); hull = np.zeros_like(mk); cv2.fillPoly(hull, [cv2.convexHull(np.vstack(cnts))], 1)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32); under = (hull > 0) & (mk == 0); band = (cv2.dilate(hull, np.ones((41, 41), np.uint8)) > 0) & (hull == 0)
    o = dict(length=round(length, 1), ring_w=ring_w, n_boxes=len(bx), len_ratio=round(length / ring_w, 2) if bx else np.nan)
    for nm, sel in (("under", under), ("out", band)):
        if sel.sum() < 100: o.update({f"{nm}_L": np.nan, f"{nm}_chroma": np.nan, f"{nm}_blue": np.nan}); continue
        L, a_, b_ = np.median(lab[sel], 0); o.update({f"{nm}_L": round(float(L), 1), f"{nm}_chroma": round(float(np.hypot(a_ - 128, b_ - 128)), 1), f"{nm}_blue": round(float(128 - b_), 1)})
    o["under_minus_out_L"] = round(o["under_L"] - o["out_L"], 1) if not (np.isnan(o["under_L"]) or np.isnan(o["out_L"])) else np.nan
    return o

def build_extra():
    """islands_extra.csv: extra_feats per row of islands.csv, joined on (frame, area). fx uses the qq JSONs (they carry viz.boxes)."""
    I = pd.read_csv(os.path.join(OUT, "islands.csv"), dtype={"set": str}); want = set(zip(I.frame, I.area)); rows = []
    for gen in (frames_1024, frames_1027, frames_fx):
        for st, fr, truth, plc, fp, masks, stacks in gen():
            img = read_img(fp); H, W = img.shape[:2]
            for x, mk in kept_islands(masks, stacks, W, H):
                mk = mk.astype(np.uint8); a = int(mk.sum())
                if (fr, a) in want: rows.append(dict(frame=fr, area=a, **extra_feats(img, mk, x)))
        print(st, "done", flush=True)
    E = pd.DataFrame(rows).drop_duplicates(["frame", "area"]); E.to_csv(os.path.join(OUT, "islands_extra.csv"), index=False)
    print("joined", len(E), "of", len(I))

def score(e, t):
    d = np.round(np.asarray(e, float)) - np.asarray(t, float)
    return dict(n=len(d), exact=np.mean(d == 0), pm1=np.mean(abs(d) <= 1), pm2=np.mean(abs(d) <= 2), mae=np.mean(abs(d)), bias=np.mean(d))

def fmt(s): return f"{s['exact']*100:3.0f}/{s['pm1']*100:3.0f}/{s['pm2']*100:3.0f}/{s['mae']:.2f}"

def load(draped=None):
    """islands + frames; missing heads (pool skipped) -> rings if rings > 0 else peaks_p; missing peaks_top3 -> peaks_p. draped(row) -> bool relabels."""
    I = pd.read_csv(os.path.join(OUT, "islands.csv")); F = pd.read_csv(os.path.join(OUT, "frames.csv"))
    I["heads_missing"] = I.heads.isna(); I["heads"] = I.heads.fillna(I.rings.where(I.rings > 0, I.peaks_p)); I["peaks_top3"] = I.peaks_top3.fillna(I.peaks_p)
    if draped is not None: I.loc[(I.state != "SMALL") & I.apply(draped, axis=1), "state"] = "DRAPED"
    return I, F

def design(I, F, states):
    """X[frame, state*K + k] = sum of source k over the frame's islands in that state."""
    K = len(SOURCES); idx = {f: i for i, f in enumerate(F.frame)}; X = np.zeros((len(F), len(states) * K))
    for r in I.itertuples():
        j = states.index(r.state) * K; X[idx[r.frame], j:j + K] += [getattr(r, s) for s in SOURCES]
    return X

def fit_w(X, t, wt, states, loss="l1"):
    """w >= 0, per-state sum = 1. l1: LP (minimise weighted sum |Xw - t|); l2: SLSQP. States with no mass in X keep w = None (-> gate)."""
    from scipy.optimize import linprog, minimize
    K = len(SOURCES); S = len(states); P = S * K; n = len(t)
    Aeq = np.zeros((S, P))
    for s in range(S): Aeq[s, s * K:(s + 1) * K] = 1
    if loss == "l1":
        c = np.r_[np.zeros(P), wt]; A = np.block([[X, -np.eye(n)], [-X, -np.eye(n)]]); b = np.r_[t, -t]
        res = linprog(c, A_ub=A, b_ub=b, A_eq=np.c_[Aeq, np.zeros((S, n))], b_eq=np.ones(S), bounds=[(0, None)] * (P + n), method="highs"); w = res.x[:P]
    else:
        res = minimize(lambda w: np.sum(wt * (X @ w - t) ** 2), np.ones(P) / K, method="SLSQP", bounds=[(0, 1)] * P, constraints=[dict(type="eq", fun=lambda w: Aeq @ w - 1)]); w = res.x
    W = {}
    for s, st in enumerate(states):
        W[st] = None if X[:, s * K:(s + 1) * K].sum() == 0 else np.round(w[s * K:(s + 1) * K], 3)
    return W

def apply_w(I, F, W):
    est = dict.fromkeys(F.frame, 0.0)
    for r in I.itertuples():
        w = W.get(r.state); est[r.frame] += r.gate_count if w is None else float(np.dot(w, [getattr(r, s) for s in SOURCES]))
    e = np.array([est[f] for f in F.frame]); e = np.where((np.round(e) == 0) & (F.readout.values > 0) & (F.n_isl.values > 0), F.readout.values, e)
    return np.round(e)

BANDS = (("<=7", 0, 7), ("8-12", 8, 12), (">=13", 13, 99))

def loso(I, F, states, loss, label):
    sets = ["1024", "1027", "fx"]; lines = [f"### {label} (loss {loss})", "", "| test set | n | pool alone | readout | gate (current) | **weighted** | weighted, fit on ALL 3 (in-sample) |", "|---|---|---|---|---|---|---|"]
    F = F.copy(); F["set"] = F.set.astype(str); I = I.copy(); I["set"] = I.set.astype(str)
    allW = fit_w(design(I, F, states), F.truth.values, (1 / F.groupby("set").frame.transform("count")).values, states, loss); F["w_all"] = apply_w(I, F, allW)
    band_rows = []; per = {}; Ws = {}
    for test in sets:
        tr = F.set != test; Ft, It = F[tr].reset_index(drop=True), I[I.set != test]
        W = fit_w(design(It, Ft, states), Ft.truth.values, (1 / Ft.groupby("set").frame.transform("count")).values, states, loss); Ws[test] = W
        g = F[~tr].copy(); g["weighted"] = apply_w(I[I.set == test], g, W); per[test] = g
        lines.append(f"| {test} | {len(g)} | {fmt(score(g.pool, g.truth))} | {fmt(score(g.readout, g.truth))} | {fmt(score(g.gate, g.truth))} | **{fmt(score(g.weighted, g.truth))}** | {fmt(score(g.w_all, g.truth))} |")
        for b, lo, hi in BANDS:
            h = g[(g.truth >= lo) & (g.truth <= hi)]
            if len(h): band_rows.append(f"| {test} | {b} | {len(h)} | {fmt(score(h.pool, h.truth))} | {fmt(score(h.readout, h.truth))} | {fmt(score(h.gate, h.truth))} | **{fmt(score(h.weighted, h.truth))}** |")
    lines += ["", "By truth band:", "", "| test set | truth | n | pool | readout | gate | **weighted** |", "|---|---|---|---|---|---|---|"] + band_rows
    return lines, Ws, allW, per

def lotakeout(I, F, states, loss, only=None):
    """Round 6 held out ONE TAKE at a time (both cameras; every take is a different count, so the count is never seen): train on the
    two bench sets + the other five takes, test on the held-out take. only = fit just these states, the rest keep the gate's pick."""
    F = F.copy(); F["set"] = F.set.astype(str); I = I.copy(); I["set"] = I.set.astype(str)
    take = lambda fr: re.match(r"(fx\d+_[^_]+)_", fr).group(1) if fr.startswith("fx") else None
    F["take"] = F.frame.map(take); I["take"] = I.frame.map(take); out = []; Ws = {}
    for tk in sorted(F["take"].dropna().unique()):
        tr = F["take"].fillna("") != tk; Ft = F[tr].reset_index(drop=True); grp = Ft.set.where(Ft.set != "fx", "fx")
        W = fit_w(design(I[I["take"].fillna("") != tk], Ft, states), Ft.truth.values, (1 / grp.map(grp.value_counts())).values, states, loss)
        if only: W = {k: (v if k in only else None) for k, v in W.items()}
        g = F[~tr].copy(); g["weighted"] = apply_w(I[I["take"] == tk], g, W); out.append(g); Ws[tk] = W
    return pd.concat(out), Ws

def gate_plus(I, F, states, loss, only):
    """bench sets held out (fit on the other two sets incl. fx), only `only` states fitted, rest = gate."""
    F = F.copy(); F["set"] = F.set.astype(str); I = I.copy(); I["set"] = I.set.astype(str); res = {}
    for test in ("1024", "1027"):
        tr = F.set != test; Ft = F[tr].reset_index(drop=True)
        W = fit_w(design(I[I.set != test], Ft, states), Ft.truth.values, (1 / Ft.groupby("set").frame.transform("count")).values, states, loss)
        W = {k: (v if k in only else None) for k, v in W.items()}; g = F[~tr].copy(); g["weighted"] = apply_w(I[I.set == test], g, W); res[test] = (g, W)
    return res

# ---- round 2 (2026-10-28 pm): DENSE cap, second drape cue, coherence sweep — every threshold set from the TRAINING fold only ----
TAKE = lambda fr: (re.match(r"(fx\d+_[^_]+)_", fr).group(1) if str(fr).startswith("fx") else None)

def folds(I, F):
    """(name, train_frames_mask, test_frames_mask): 1024 held out, 1027 held out, then each Round 6 take held out (both cameras)."""
    yield "1024", F.set != "1024", F.set == "1024"
    yield "1027", F.set != "1027", F.set == "1027"
    for tk in sorted(F["take"].dropna().unique()): yield tk, F["take"].fillna("") != tk, F["take"] == tk

def heldout(I0, F0, rule=None, cap=None, loss="l1"):
    """rule(I_train) -> callable(I) -> bool DRAPED mask (applied to non-SMALL); None = no DRAPED. cap = k: DENSE count = min(gate, k*heads).
    Returns test predictions for every fold concatenated (each frame predicted once) + the DRAPED weights per fold."""
    I0 = I0.copy(); F0 = F0.copy(); I0["take"] = I0.frame.map(TAKE); F0["take"] = F0.frame.map(TAKE)
    I0["gate_count"] = I0.gate_count.astype(float)
    if cap: I0.loc[I0.state == "DENSE", "gate_count"] = np.minimum(I0.gate_count, cap * I0.heads)
    preds = []; Ws = {}
    for nm, tr, te in folds(I0, F0):
        I = I0.copy(); trf = set(F0.frame[tr]); states = list(STATES)
        if rule is not None:
            f = rule(I[I.frame.isin(trf)]); I.loc[(I.state != "SMALL") & f(I), "state"] = "DRAPED"; states.append("DRAPED")
        Ft = F0[tr].reset_index(drop=True); grp = Ft.set
        W = fit_w(design(I[I.frame.isin(trf)], Ft, states), Ft.truth.values, (1 / grp.map(grp.value_counts())).values, states, loss)
        W = {k: (v if k == "DRAPED" else None) for k, v in W.items()}; Ws[nm] = W.get("DRAPED")
        g = F0[te].copy(); g["pred"] = apply_w(I[I.frame.isin(set(g.frame))], g, W); g["fold"] = nm; preds.append(g)
    return pd.concat(preds), Ws

def rows3(P, col="pred"):
    return {k: score(P[P.set == k][col], P[P.set == k].truth) for k in ("1024", "1027", "fx")}

def r3(P, col="pred"): return " | ".join(fmt(v) for v in rows3(P, col).values())

def coh_rule(t): return lambda Itr: (lambda I: I.coherence < t)

def cue_rule(cue, mode, coh_t=0.5, q=0.95):
    """threshold for `cue` from the TRAINING fold: direction = sign of (fx median - bench median) on training non-SMALL islands;
    thr = q-quantile of training BENCH islands in that direction (fires on <= 5 % of training bench). mode: OR / AND / ALONE with coh < coh_t."""
    def build(Itr):
        J = Itr[Itr.state != "SMALL"]; fx, bn = J[J.set == "fx"][cue].dropna(), J[J.set != "fx"][cue].dropna(); up = fx.median() >= bn.median()
        thr = bn.quantile(q) if up else bn.quantile(1 - q)
        def f(I):
            v = I[cue]; hit = (v > thr) if up else (v < thr); hit = hit.fillna(False); c = I.coherence < coh_t
            return {"OR": c | hit, "AND": c & hit, "ALONE": hit}[mode]
        f.thr, f.up = thr, up; return f
    return build

def round2(loss="l1"):
    from sklearn.metrics import roc_auc_score
    I, F = load(); E = pd.read_csv(os.path.join(OUT, "islands_extra.csv")); I = I.merge(E, on=["frame", "area"], how="left")
    I["set"] = I.set.astype(str); F["set"] = F.set.astype(str); L = []
    base, _ = heldout(I, F); d5, Wd = heldout(I, F, coh_rule(0.5))
    L += ["## held-out rows (1024 set-out | 1027 set-out | fx take-out), exact/±1/±2/MAE", "", "| variant | 10-24 | 10-27 | fx |", "|---|---|---|---|",
          f"| gate (today) | {' | '.join(fmt(score(F[F.set == k].gate, F[F.set == k].truth)) for k in ('1024', '1027', 'fx'))} |",
          f"| pool alone | {' | '.join(fmt(score(F[F.set == k].pool, F[F.set == k].truth)) for k in ('1024', '1027', 'fx'))} |",
          f"| gate + DRAPED coh<0.5 | {r3(d5).replace(' | ', ' | ')} |"]
    # 1. DENSE cap
    cap_rows = {}
    for k in (1.25, 1.5, 2.0):
        c, _ = heldout(I, F, None, k); cd, _ = heldout(I, F, coh_rule(0.5), k); cap_rows[k] = cd
        L += [f"| gate + DENSE cap {k}×heads | {r3(c)} |", f"| gate + DRAPED coh<0.5 + DENSE cap {k}×heads | {r3(cd)} |"]
    cd = cap_rows[1.5]; w = cd[cd.frame.str.contains("fx20_auto_cam129_003[34]")][["frame", "truth", "gate", "pred"]]
    L += ["", "fx20 cam129 0033/0034 with DRAPED + cap 1.5:", "", w.to_string(index=False), ""]
    dense_bench = I[(I.set != "fx") & (I.state == "DENSE")]; hit = dense_bench[dense_bench.gate_count > 1.5 * dense_bench.heads]
    L += [f"bench DENSE islands: {len(dense_bench)}; capped at 1.5×heads: {len(hit)} -> " + ", ".join(f"{r.frame} (gate {r.gate_count}, heads {int(r.heads)}, truth {int(r.truth)})" for r in hit.itertuples()), ""]
    # 2. second cue
    cues = ["aspect", "solidity", "n_enclosed", "t_spread", "spread", "len_ratio", "length", "under_L", "under_chroma", "under_blue", "out_L", "out_chroma", "out_blue", "under_minus_out_L"]
    J = I[I.state != "SMALL"]; y = (J.set == "fx").astype(int); esc = J[(J.set != "fx") | (J.coherence >= 0.5)]; ye = (esc.set == "fx").astype(int)
    L += ["## second drape cue", "", "AUC fx vs bench (non-SMALL islands; >0.5 = higher on fx); 'escapees' = fx islands with coherence >= 0.5 vs bench.", "",
          "| cue | fx median | bench median | AUC all | AUC escapees | OR 10-24 | OR 10-27 | OR fx | AND 10-24 | AND 10-27 | AND fx | thr (all-data) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    best = {}
    for c in cues:
        v, ve = J[c], esc[c]; ok, oke = v.notna(), ve.notna()
        auc = roc_auc_score(y[ok], v[ok]) if ok.sum() > 10 else np.nan; auce = roc_auc_score(ye[oke], ve[oke]) if oke.sum() > 10 else np.nan
        po, _ = heldout(I, F, cue_rule(c, "OR")); pa, _ = heldout(I, F, cue_rule(c, "AND")); f = cue_rule(c, "OR")(I[I.set != "fx"].assign(set=I.set) if False else I)
        best[c] = po
        L.append(f"| {c} | {J[J.set == 'fx'][c].median():.2f} | {J[J.set != 'fx'][c].median():.2f} | {auc:.2f} | {auce:.2f} | {r3(po)} | {r3(pa)} | {'>' if f.up else '<'} {f.thr:.2f} |")
    # 3. coherence sweep
    L += ["", "## coherence threshold sweep (DRAPED = coh < t; held-out rows)", "", "| t | 10-24 | 10-27 | fx | bench islands DRAPED | fx islands DRAPED |", "|---|---|---|---|---|---|"]; sweep = []
    for t in (0.40, 0.45, 0.50, 0.55, 0.60):
        P, _ = heldout(I, F, coh_rule(t)); rr = rows3(P); sweep.append((t, rr))
        L.append(f"| {t:.2f} | {' | '.join(fmt(v) for v in rr.values())} | {int(((I.set != 'fx') & (I.state != 'SMALL') & (I.coherence < t)).sum())} | {int(((I.set == 'fx') & (I.state != 'SMALL') & (I.coherence < t)).sum())} |")
    # nested: each fold picks t by its own TRAINING frames (min MAE, fit + score in-sample on train)
    def nested_rule(Itr):
        trf = set(Itr.frame); Ft = F[F.frame.isin(trf)].reset_index(drop=True); best_t, best_m = None, 9e9
        for t in (0.40, 0.45, 0.50, 0.55, 0.60):
            It = Itr.copy(); It.loc[(It.state != "SMALL") & (It.coherence < t), "state"] = "DRAPED"; st = STATES + ["DRAPED"]
            W = fit_w(design(It, Ft, st), Ft.truth.values, (1 / Ft.set.map(Ft.set.value_counts())).values, st); W = {k: (v if k == "DRAPED" else None) for k, v in W.items()}
            m = np.mean([score(apply_w(It[It.frame.isin(set(g.frame))], g, W), g.truth)["mae"] for _, g in Ft.groupby("set")])
            if m < best_m: best_t, best_m = t, m
        nested_rule.picked.append(best_t); return lambda I: I.coherence < best_t
    nested_rule.picked = []; P, _ = heldout(I, F, nested_rule)
    L += ["", f"nested (each fold picks t on its own training frames, mean-of-sets MAE): picked {nested_rule.picked} -> {r3(P)}"]
    open(os.path.join(OUT, "round2.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
    # curve plot
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ts = [t for t, _ in sweep]; fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for k, col in (("1024", "#888"), ("1027", "#2a7"), ("fx", "#c40")):
        ax[0].plot(ts, [r[k]["mae"] for _, r in sweep], "o-", color=col, label=k); ax[1].plot(ts, [100 * r[k]["pm1"] for _, r in sweep], "o-", color=col, label=k)
    for a_, nm in zip(ax, ("MAE (held out)", "±1 % (held out)")): a_.set_xlabel("DRAPED = coherence < t"); a_.set_title(nm); a_.grid(alpha=.3)
    ax[0].legend(); fig.tight_layout(); fig.savefig(os.path.join(OUT, "coherence_sweep.png"), dpi=130)

DRAPED_MODE = {"SMALL": [0, 0, 1.00, 0], "TUMBLED": [0.14, 0.86, 0, 0], "COMPACT": None, "FANNED": [0.31, 0.14, 0.55, 0],
               "DENSE": [0.02, 0.09, 0.35, 0.54], "LOOSE": [0.08, 0.45, 0.14, 0.33]}   # docs/SCENE_MODE_SPEC_2026-10-28.md; None = gate's pick

def scene_rows():
    """Validation rows for docs/SCENE_MODE_SPEC_2026-10-28.md: bench mode (gate, DENSE cap 1.5) and draped mode (DRAPED_MODE table, in-sample)
    on all three sets, draped mode leave-one-take-out on Round 6 (refit per fold), and the count of frames whose float total ends in .5."""
    I, F = load(); I["set"] = I.set.astype(str); F["set"] = F.set.astype(str); I["gate_count"] = I.gate_count.astype(float)
    Ic = I.copy(); m = Ic.state == "DENSE"; Ic.loc[m, "gate_count"] = np.minimum(Ic.gate_count[m], 1.5 * Ic.heads[m])
    W = {k: (None if v is None else np.array(v, float)) for k, v in DRAPED_MODE.items()}; bench = dict.fromkeys(STATES)
    raw = dict.fromkeys(F.frame, 0.0)
    for r in I.itertuples(): w = W[r.state]; raw[r.frame] += r.gate_count if w is None else float(np.dot(w, [getattr(r, s) for s in SOURCES]))
    half = sum(abs((v % 1) - 0.5) < 1e-9 for f, v in raw.items() if f.startswith("fx"))
    rows = {"bench mode = gate": apply_w(I, F, bench), "bench mode + DENSE cap 1.5": apply_w(Ic, F, bench), "draped mode, table weights (in-sample)": apply_w(I, F, W)}
    for nm, e in rows.items(): print(f"| {nm} | " + " | ".join(fmt(score(e[F.set == k], F.truth[F.set == k])) for k in ("1024", "1027", "fx")) + " |")
    Ix, Fx = I[I.set == "fx"].copy(), F[F.set == "fx"].reset_index(drop=True); Fx["take"] = Fx.frame.map(TAKE); Ix["take"] = Ix.frame.map(TAKE); out = []
    for tk in sorted(Fx["take"].unique()):
        tr = Fx["take"] != tk; Ft = Fx[tr].reset_index(drop=True); Wf = fit_w(design(Ix[Ix["take"] != tk], Ft, STATES), Ft.truth.values, np.ones(len(Ft)) / len(Ft), STATES)
        g = Fx[~tr].copy(); g["pred"] = apply_w(Ix[Ix["take"] == tk], g, Wf); out.append(g)
    P = pd.concat(out); print(f"| draped mode, leave-one-take-out (refit per fold) | — | — | {fmt(score(P.pred, P.truth))} |")
    print(f"fx frames whose draped float total is exactly x.5: {half}")
    F["draped"] = rows["draped mode, table weights (in-sample)"]; F["bench"] = rows["bench mode + DENSE cap 1.5"]
    F[["set", "frame", "truth", "readout", "gate", "bench", "draped"]].to_csv(os.path.join(OUT, "scene_mode_reference.csv"), index=False)

def wtable(Ws, allW, states):
    L = ["| state | trained on | " + " | ".join(SOURCES) + " |", "|---|---|" + "---|" * len(SOURCES)]
    for st in states:
        for nm, W in [("all 3", allW)] + [(f"not {k}", v) for k, v in Ws.items()]:
            w = W.get(st); L.append(f"| {st} | {nm} | " + (" | ".join(f"{x:.2f}" for x in w) if w is not None else " | ".join(["(gate)"] * len(SOURCES))) + " |")
    return L

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=("build", "check", "fit", "extra", "round2", "scene")); ap.add_argument("--loss", default="l1"); ap.add_argument("--draped", default="")
    a = ap.parse_args()
    if a.cmd == "build": build()
    if a.cmd == "extra": build_extra(); raise SystemExit
    if a.cmd == "round2": round2(a.loss); raise SystemExit
    if a.cmd == "scene": scene_rows(); raise SystemExit
    F = pd.read_csv(os.path.join(OUT, "frames.csv"), dtype={"set": str})
    for s, g in F.groupby("set", sort=False): print(s, len(g), "pool", fmt(score(g.pool, g.truth)), "readout", fmt(score(g.readout, g.truth)), "gate", fmt(score(g.gate, g.truth)))
    if a.cmd == "fit":
        dr = eval("lambda r: " + a.draped) if a.draped else None; I, F = load(dr); states = STATES + (["DRAPED"] if dr else [])
        lines, Ws, allW, per = loso(I, F, states, a.loss, "DRAPED: " + a.draped if dr else "six sensed states")
        print("\n".join(lines)); print("\n".join(wtable(Ws, allW, states)))
        for only in (None, ["DRAPED"]) if dr else (None,):
            g, Wt = lotakeout(I, F, states, a.loss, only); nm = "all states fitted" if only is None else "gate + fitted DRAPED only"
            print(f"\nRound 6 leave-one-take-out ({nm}): weighted {fmt(score(g.weighted, g.truth))} | pool {fmt(score(g.pool, g.truth))} | gate {fmt(score(g.gate, g.truth))}")
            for tk, h in g.groupby("take"): print(f"  {tk} truth {int(h.truth.iloc[0])} n {len(h)}: weighted {fmt(score(h.weighted, h.truth))} pool {fmt(score(h.pool, h.truth))} gate {fmt(score(h.gate, h.truth))}  DRAPED w {Wt[tk].get('DRAPED')}")
            if only:
                for t, (h, W) in gate_plus(I, F, states, a.loss, only).items(): print(f"  bench {t} held out: gate+DRAPED {fmt(score(h.weighted, h.truth))} vs gate {fmt(score(h.gate, h.truth))}  DRAPED w {W.get('DRAPED')}")
            g.to_csv(os.path.join(OUT, f"fx_takeout_{'all' if only is None else 'drapedonly'}_{a.loss}.csv"), index=False)
