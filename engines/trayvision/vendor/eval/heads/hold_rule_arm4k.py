"""hold_rule_arm4k.py — simulate the display HOLD rules on the arm4k occlusion truth (JSON only, no frames, no S3, no tower).

Input   xref_pipeline/s3_samples_2026-10-28/arm4k/occ_truth_n102.jsonl  (102 clips, per-frame per-group rows; treated as DATA)
Rules   re-implemented from live_loop.py lines ~130-148 (never imported, never edited):
          none        shown = final every frame
          hyst2       2-frame hysteresis; RESET (shown = final) when total island area jumps > 25 % frame to frame
          hyst2freeze the candidate fix: same hysteresis, but an area jump FREEZES the display (pending cleared, shown kept)
          mode7       mode of the last 7 finals, change only when >= 4 agree, a +/-1 change needs all 7, history RESET on a transition
                      (kept-island count change; the NO_RINGS branch cannot be modelled from this JSON)
          mode7plain  the same vote with no transition trigger
          mode7p5     CANDIDATE (not in live_loop.py): the plain vote with the +/-1 dead-band removed — any change needs 5 of the last 7
Reading models (what the counter "sees" per group, summed to the tray total):
          nvis        n_vis (tools with >= 200 px visible)      — brief-literal; nearly never dips in this data (1 / 224 groups)
          pix         n_place - round(n_place * occ_px / base_px) — pessimistic proxy: the counter loses exactly the hidden share
          the tray total then gets +/-1 reading noise per frame with p = 0.3 (sign random), clamped at 0 — the readout's measured flicker
Warm-up  60 static frames of the untouched tray (fresh noise) run through every rule before each clip so the display has settled;
          only the clip's own frames are scored
Truth   n_place per frame (prior N before place_f, N+1 after, straight from the rows)
Islands  kept-island count = groups with vis_px > 0 (+1 while the arm overlaps any group's dilated half, --arm-island, default on:
          the live sessions showed the hand splitting / adding islands)
Area     sum of vis_px over groups (visible metal, the stand-in for the kept stacks' qq area). At 30 fps nothing jumps > 25 % frame
          to frame, so --jump-on-arm makes arm entry / exit count as a jump (the brief's premise) and --stride 40 approximates the
          live loop's ~1.4 s/frame cadence (estimate: clip fps is not in the JSON; 30 fps assumed)

usage: /usr/bin/python3 hold_rule_arm4k.py --jsonl <occ_truth_n102.jsonl> --out <dir> [--seeds 20] [--stride 1] [--p-noise 0.3] [--jump-on-arm] [--warmup 60]
"""
import argparse, collections, csv, json, os, random, statistics, sys, zlib

RULES = ("none", "hyst2", "hyst2freeze", "mode7", "mode7plain", "mode7p5")


def load(path):
    clips = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            cl = r["clip"]; cols = r["frames"]["cols"]; ix = {c: i for i, c in enumerate(cols)}
            ng = len(cl["groups"]); nf = int(cl["frames"])
            per = [[None] * nf for _ in range(ng)]
            for row in r["frames"]["rows"]:
                f, gi = int(row[ix["frame"]]), int(row[ix["gi"]])
                per[gi][f] = dict(n_place=int(row[ix["n_place"]]), n_vis=int(row[ix["n_vis"]]), occ=float(row[ix["occ_px"]]),
                                  base=float(row[ix["base_px"]]), vis=float(row[ix["vis_px"]]), near=int(row[ix["near"]]),
                                  arm_dil=float(row[ix["arm_in_dil10_half"]]), arm_core=float(row[ix["arm_in_core_half"]]))
            assert all(x is not None for g in per for x in g), cl["clip"]
            clips.append(dict(id=cl["clip"], place_f=int(cl["place_f"]), lower_f=int(cl["lower_f"]), nf=nf, groups=per,
                              N=[g["N"] for g in cl["groups"]], tgt=[bool(g["tgt_member"]) for g in cl["groups"]]))
    return clips


def frame_signals(clip, model, rng, p_noise, arm_island):
    """Per frame: truth, final (noisy tray reading), area, kept-island count, arm_over (bool)."""
    out = []
    for f in range(clip["nf"]):
        truth = 0; final = 0; area = 0.0; kept = 0; arm_over = False
        for g in clip["groups"]:
            x = g[f]; truth += x["n_place"]
            if model == "nvis":
                read = x["n_vis"]
            else:
                read = x["n_place"] - int(round(x["n_place"] * (x["occ"] / x["base"] if x["base"] > 0 else 0.0)))
            final += max(0, read)
            area += x["vis"]
            if x["vis"] > 0: kept += 1
            if x["arm_dil"] > 0: arm_over = True
        if arm_island and arm_over:
            kept += 1                                           # the hand shows up as an extra island (live sessions: islands 1 -> 3-4 on entry)
        if rng.random() < p_noise:                              # the readout's +/-1 flicker, once per frame on the tray total
            final = max(0, final + rng.choice((-1, 1)))
        out.append(dict(truth=truth, final=final, area=area, kept=kept, arm_over=arm_over))
    return out


def warmup(sig, rng, p_noise, n):
    """n static frames of the clip's first state (fresh noise) so every rule has settled on the untouched tray before the clip starts."""
    base = sig[0]; out = []
    for _ in range(n):
        s = dict(base); s["final"] = max(0, base["truth"] + (rng.choice((-1, 1)) if rng.random() < p_noise else 0)); out.append(s)
    return out


def run_rule(rule, sig, stride, n_warm=0, jump_on_arm=False):
    """Faithful re-implementation of live_loop.py's display block, applied at every `stride`-th frame; the display is held between updates.
    The first n_warm frames are warm-up (returned too; the caller slices them off). jump_on_arm: the arm entering / leaving the tray
    counts as an area jump (the brief's premise: the hand entering IS an area jump for the live loop at its own cadence)."""
    shown = None; pending = None; prev_area = None; hold_hist = []; last_isl = None; prev_arm = None
    shown_seq = []; resets = 0
    for f, s in enumerate(sig):
        if f % stride:
            shown_seq.append(shown if shown is not None else s["final"]); continue
        final = s["final"]; area_now = s["area"]; kept = s["kept"]
        restaged = prev_area is not None and prev_area > 0 and abs(area_now - prev_area) / prev_area > 0.25
        if jump_on_arm and prev_arm is not None and s["arm_over"] != prev_arm: restaged = True
        prev_area = area_now; prev_arm = s["arm_over"]
        if rule == "none":
            shown = final
        elif rule in ("mode7", "mode7plain", "mode7p5"):
            transition = rule == "mode7" and (last_isl is not None and kept != last_isl); last_isl = kept
            if transition:
                hold_hist = []; resets += 1
            else:
                hold_hist.append(final); del hold_hist[:-7]
                m, c = collections.Counter(hold_hist).most_common(1)[0]
                if shown is None: shown = m
                elif rule == "mode7p5":
                    if c >= 5 and m != shown: shown = m
                elif c >= 4 and m != shown and not (abs(m - shown) <= 1 and c < 7): shown = m
            if shown is None: shown = final
        elif rule == "hyst2":
            if shown is None or restaged:
                if restaged: resets += 1
                shown = final; pending = None
            elif final != shown:
                shown = final if pending == final else shown; pending = final if pending != final else None
            else:
                pending = None
        elif rule == "hyst2freeze":
            if shown is None:
                shown = final; pending = None
            elif restaged:
                pending = None; resets += 1          # FREEZE: keep shown, drop any pending change
            elif final != shown:
                shown = final if pending == final else shown; pending = final if pending != final else None
            else:
                pending = None
        shown_seq.append(shown)
    return shown_seq, resets


def score(clip, sig, shown):
    nf = clip["nf"]; truth = [s["truth"] for s in sig]; pf = clip["place_f"]
    wrong = sum(1 for f in range(nf) if shown[f] != truth[f]) / nf
    changes = sum(1 for f in range(1, nf) if shown[f] != shown[f - 1])
    # lag: first frame >= place_f at which the display shows the new truth; censored to nf - place_f if never
    target = truth[pf]; step = truth[pf] != truth[pf - 1]   # the tray total only steps when the placed tool joins a tracked group (23 / 102 clips)
    lag = next((f - pf for f in range(pf, nf) if shown[f] == target), nf - pf); reached = any(shown[f] == target for f in range(pf, nf))
    # dip: the display ever goes DOWN (truth never decreases in these clips, so every downward change is wrong); lag after place_f is NOT a dip
    dip = any(shown[f] < shown[f - 1] for f in range(1, nf))
    # hand-pass window: frames where the arm overlaps any group (dilated half); downward change inside that window
    pass_frames = [f for f in range(1, nf) if sig[f]["arm_over"]]
    dip_pass = any(shown[f] < shown[f - 1] for f in pass_frames)
    pre_ok = shown[max(0, clip["lower_f"] - 1)] == truth[max(0, clip["lower_f"] - 1)]   # display correct just before the hand reaches in
    return dict(wrong=wrong, changes=changes, lag=lag, reached=reached, dip=dip, dip_pass=dip_pass, n_pass=len(pass_frames), pre_ok=pre_ok, step=step)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=20); ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--p-noise", type=float, default=0.3); ap.add_argument("--no-arm-island", action="store_true")
    ap.add_argument("--warmup", type=int, default=60, help="static warm-up frames before each clip (not scored)")
    ap.add_argument("--jump-on-arm", action="store_true", help="arm entry/exit counts as an area jump for hyst2 / hyst2freeze")
    ap.add_argument("--plots", nargs="*", default=["2172_1_t08", "2036_1_t41", "2026_1_t04"], help="clip ids for the timeline plots")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    clips = load(a.jsonl); arm_island = not a.no_arm_island
    models = ("nvis", "pix")
    per_clip = []; agg = {(m, r): collections.defaultdict(list) for m in models for r in RULES}
    reset_counts = {(m, r): 0 for m in models for r in RULES}; jump_frames = {m: 0 for m in models}; tot_frames = 0
    keep_for_plot = {}
    for clip in clips:
        tot_frames += clip["nf"]
        for m in models:
            for seed in range(a.seeds):
                rng = random.Random(seed * 1000003 + zlib.crc32(clip["id"].encode()))   # crc32, not hash(): str hashes are salted per process
                sig = frame_signals(clip, m, rng, a.p_noise, arm_island); wsig = warmup(sig, rng, a.p_noise, a.warmup) + sig
                if seed == 0:
                    prev = None
                    for f in range(0, clip["nf"], a.stride):
                        ar = sig[f]["area"]
                        if prev is not None and prev > 0 and abs(ar - prev) / prev > 0.25: jump_frames[m] += 1
                        prev = ar
                for r in RULES:
                    shown, resets = run_rule(r, wsig, a.stride, a.warmup, a.jump_on_arm); shown = shown[a.warmup:]; sc = score(clip, sig, shown)
                    reset_counts[(m, r)] += resets
                    for k, v in sc.items(): agg[(m, r)][k].append(v)
                    per_clip.append(dict(clip=clip["id"], model=m, seed=seed, rule=r, nf=clip["nf"], place_f=clip["place_f"], n_pass=sc["n_pass"],
                                         wrong_pct=round(100 * sc["wrong"], 2), changes=sc["changes"], lag=sc["lag"], reached=int(sc["reached"]),
                                         dip=int(sc["dip"]), dip_pass=int(sc["dip_pass"]), pre_ok=int(sc["pre_ok"]), step=int(sc["step"])))
                    if seed == 0 and clip["id"] in a.plots:
                        keep_for_plot.setdefault((clip["id"], m), dict(sig=sig, clip=clip, shown={}))["shown"][r] = shown
    with open(os.path.join(a.out, "per_clip.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_clip[0].keys())); w.writeheader(); w.writerows(per_clip)
    summary = {}
    lines = []
    for m in models:
        lines.append(f"\n## reading model: {m}   (seeds {a.seeds}, stride {a.stride}, p_noise {a.p_noise}, arm_island {arm_island}, warmup {a.warmup}, jump_on_arm {a.jump_on_arm}; "
                     f"area jumps >25 % at seed 0: {jump_frames[m]} of {tot_frames} frames)")
        lines.append("| rule | wrong-frame % (mean) | changes / clip (mean · median) | lag frames, step clips only (median · p90 · never-reached %) | dip rate % (display ever goes down) | dip rate % (down during hand pass) | correct before pass % | resets/triggers per clip |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for r in RULES:
            g = agg[(m, r)]; n = len(g["wrong"])
            lagv = [l for l, st in zip(g["lag"], g["step"]) if st]; lag_sorted = sorted(lagv); ns = len(lagv)   # step clips only
            reach = [x for x, st in zip(g["reached"], g["step"]) if st]
            row = dict(wrong_pct=round(100 * statistics.mean(g["wrong"]), 2), changes_mean=round(statistics.mean(g["changes"]), 2),
                       changes_median=statistics.median(g["changes"]), lag_median=statistics.median(lagv), lag_p90=lag_sorted[int(0.9 * (ns - 1))],
                       never_reached_pct=round(100 * (1 - statistics.mean(reach)), 2), n_step_clips=ns // a.seeds, dip_rate=round(100 * statistics.mean(g["dip"]), 2),
                       dip_pass_rate=round(100 * statistics.mean(g["dip_pass"]), 2), pre_ok_pct=round(100 * statistics.mean(g["pre_ok"]), 2),
                       resets_per_clip=round(reset_counts[(m, r)] / n, 3))
            summary[f"{m}/{r}"] = row
            lines.append(f"| {r} | {row['wrong_pct']} | {row['changes_mean']} · {row['changes_median']} | {row['lag_median']} · {row['lag_p90']} · {row['never_reached_pct']} | "
                         f"{row['dip_rate']} | {row['dip_pass_rate']} | {row['pre_ok_pct']} | {row['resets_per_clip']} |")
    summary["_meta"] = dict(seeds=a.seeds, stride=a.stride, p_noise=a.p_noise, arm_island=arm_island, warmup=a.warmup, jump_on_arm=a.jump_on_arm, clips=len(clips), frames=tot_frames,
                            area_jump_frames_seed0=jump_frames)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    # --- plots -------------------------------------------------------------------------------------------------------
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except Exception as e:
        print("matplotlib unavailable:", e); plt = None
    plot_paths = []
    for (cid, m), d in keep_for_plot.items():
        sig = d["sig"]; clip = d["clip"]; nf = clip["nf"]; xs = list(range(nf))
        truth = [s["truth"] for s in sig]; final = [s["final"] for s in sig]; armf = [f for f in xs if sig[f]["arm_over"]]
        if plt is None:
            continue
        fig, axes = plt.subplots(len(RULES), 1, figsize=(12, 1.9 * len(RULES) + 1), sharex=True)
        for ax, r in zip(axes, RULES):
            if armf: ax.axvspan(armf[0], armf[-1], color="#f2d8a8", alpha=0.5, lw=0, label="arm over tray" if r == RULES[0] else None)
            ax.axvline(clip["place_f"], color="#888", ls=":", lw=1); ax.axvline(clip["lower_f"], color="#bbb", ls=":", lw=1)
            ax.step(xs, final, where="post", color="#b0b0b0", lw=0.8, label="reading (noisy)")
            ax.step(xs, truth, where="post", color="#2a7f3f", lw=1.6, label="truth n_place")
            ax.step(xs, d["shown"][r], where="post", color="#c0392b", lw=1.4, label=f"shown · {r}")
            ax.set_ylabel(r, rotation=0, ha="right", va="center", fontsize=9); ax.grid(alpha=0.25)
            lo = min(min(truth), min(d["shown"][r]), min(final)); hi = max(max(truth), max(d["shown"][r]), max(final)); ax.set_ylim(lo - 1.5, hi + 1.5)
            ax.legend(loc="upper right", fontsize=7, ncol=4, frameon=False)
        axes[-1].set_xlabel("frame  (dotted: lower_f, place_f)")
        fig.suptitle(f"arm4k {cid} — reading model {m} — tray total, truth vs display per hold rule (seed 0, stride {a.stride})", fontsize=10)
        fig.tight_layout(); p = os.path.join(a.out, f"timeline_{cid}_{m}.png"); fig.savefig(p, dpi=110); plt.close(fig); plot_paths.append(p)
    if plt is not None:
        fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
        keys = [("wrong_pct", "wrong-frame %"), ("changes_mean", "display changes / clip"), ("lag_median", "lag median (frames)"), ("dip_rate", "dip rate % (display goes down)")]
        for ax, (k, lab) in zip(axes, keys):
            for j, m in enumerate(models):
                vals = [summary[f"{m}/{r}"][k] for r in RULES]
                ax.bar([i + (j - 0.5) * 0.38 for i in range(len(RULES))], vals, width=0.36, label=m, color=["#4c72b0", "#dd8452"][j])
            ax.set_xticks(range(len(RULES))); ax.set_xticklabels(RULES, rotation=30, fontsize=8); ax.set_title(lab, fontsize=9); ax.grid(axis="y", alpha=0.25)
        axes[0].legend(fontsize=8, frameon=False)
        fig.suptitle(f"arm4k hold-rule summary — {len(clips)} clips × {a.seeds} seeds, stride {a.stride}, noise ±1 p={a.p_noise}", fontsize=10)
        fig.tight_layout(); p = os.path.join(a.out, "summary_bars.png"); fig.savefig(p, dpi=110); plt.close(fig); plot_paths.append(p)
    print("plots:", *plot_paths, sep="\n  ")


if __name__ == "__main__":
    main()
