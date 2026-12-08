#!/usr/bin/env python
"""build_index.py - colsr_fusion task A1: frames.jsonl + stacks.jsonl + stats.json (+ READY) per the WORKLOG contract.

Sources are read-only.  Coordinates: continuous pixel coords, pixel (i, j) spans [i, i+1) x [j, j+1) (the roi_align
aligned=True convention): roi = [x0, y0, x1, y1] square, points = pixel CENTRES (index + 0.5).

  ~/miniconda3/bin/python build_index.py [--workers 20] [--force]      (paths under $HOLOMED_WORK, default ~/holomed)
"""
import argparse, collections, json, os, struct, sys, time
from multiprocessing import Pool
import cv2, numpy as np

H = os.path.expanduser(os.environ.get("HOLOMED_WORK", "~/holomed"))
OUT = f"{H}/colsr_fusion/index"
SRC = {
    "c2k": f"{H}/colsr_stackgen/data_c2k",
    "n20": f"{H}/caly/count/out_smoke_n20",
    "o400": f"{H}/caly/stackgen/out_400_v1",
    "out": f"{H}/caly/stackgen/out",
    "rt230": f"{H}/or_foundation/mock_layout/dataset400/rt230",
}
TIPFIX = f"{H}/caly/stackgen/out_tipfix_v1"
ORDER = ("c2k", "n20", "o400", "out", "rt230")
MIN_VIS = 50                   # px: member counts as visible / gets a point
ROI_SCALE, ROI_PAD = 1.15, 16.0
COUNTED_CLASS = "Forcep"       # rt230: only ring forceps (archetype hemostat_real) are counted


def png_wh(p):
    with open(p, "rb") as f: b = f.read(24)
    assert b[:8] == b"\x89PNG\r\n\x1a\n", p
    return struct.unpack(">II", b[16:24])


def split_of(seed):            # colsr_stackgen/colsr_stack_labels.py:288-289
    return "val" if seed % 10 == 3 else "train"


# ---------------------------------------------------------------- frame lists
def list_frames():
    frames = []
    # c2k: keep.txt ids, split + rgb from manifest
    D = SRC["c2k"]; keep = [l.strip() for l in open(f"{D}/keep.txt") if l.strip()]
    man = {r["sample_id"]: r for r in map(json.loads, open(f"{D}/manifest.jsonl"))}
    assert len(keep) == len(set(keep)) == 2000 and all(k in man for k in keep)
    for sid in keep:
        r = man[sid]; sd = os.path.dirname(os.path.join(D, r["rgb"]))
        frames.append(dict(dataset="c2k", key=f'{r["case"]}/{sid}', dir=sd, rgb=os.path.join(D, r["rgb"]), split=r["split"], seed=r["seed"]))
    # stackgen family
    tip = set()
    for c in os.listdir(TIPFIX):
        if os.path.isdir(os.path.join(TIPFIX, c)) and c != "logs":
            tip |= {f"{c}/{s}" for s in os.listdir(os.path.join(TIPFIX, c)) if os.path.exists(os.path.join(TIPFIX, c, s, "meta.json"))}
    excluded = []
    for ds in ("n20", "o400", "out"):
        D = SRC[ds]
        for r in map(json.loads, open(f"{D}/manifest.jsonl")):
            key = f'{r["case"]}/{r["sample_id"]}'; sd = os.path.join(D, key)
            assert os.path.exists(os.path.join(sd, "labels.json")), sd
            if ds == "out" and key in tip:
                excluded.append(key); continue
            seed = json.load(open(os.path.join(sd, "meta.json")))["recipe"]["seed"]
            frames.append(dict(dataset=ds, key=key, dir=sd, rgb=os.path.join(sd, "rgb.png"), split=split_of(seed), seed=seed))
    assert len(excluded) == len(tip) == 30, (len(excluded), len(tip))
    # rt230
    D = SRC["rt230"]
    for f in sorted(os.listdir(f"{D}/meta")):
        vid = f[:-5]; m = json.load(open(f"{D}/meta/{f}"))
        frames.append(dict(dataset="rt230", key=vid, dir=D, rgb=os.path.join(D, m["dataset"]["files"]["image"]),
                           split="train" if m["dataset"]["split"] == "train" else "val", seed=m["dataset"]["seed"]))
    frames.sort(key=lambda r: (ORDER.index(r["dataset"]), r["key"]))
    for r in frames: r["frame_id"] = f'{r["dataset"]}/{r["key"]}'
    return frames, sorted(excluded)


# ---------------------------------------------------------------- per-frame stacks
def groups_stackgen(fr):
    lab = json.load(open(os.path.join(fr["dir"], "labels.json")))
    ids = np.load(os.path.join(fr["dir"], "masks.npz"))["ids"]
    inst = {i["instance_id"]: i for i in lab["instances"]}
    listed = {s["stack_id"] for s in lab["stacks"]}
    groups = []
    for s in lab["stacks"]:
        mem = [int(k) for k in s["member_instance_ids"]]
        assert s["count"] == len(mem) and all(k in inst for k in mem), (fr["frame_id"], s["stack_id"])
        groups.append(dict(tag=f'S{s["stack_id"]}', stack_id=int(s["stack_id"]), arrangement=s["arrangement"], members=mem))
    rebuilt = 0
    by_sid = collections.defaultdict(list)
    for i in lab["instances"]:
        if i["stack_id"] not in listed: by_sid[i["stack_id"]].append(i)
    for sid, mem in sorted(by_sid.items()):
        if sid == 0:                                   # loose forceps: one count-1 "stack" each
            for i in sorted(mem, key=lambda i: i["instance_id"]):
                groups.append(dict(tag=f'L{i["instance_id"]}', stack_id=0, arrangement="LOOSE", members=[int(i["instance_id"])]))
        else:                                          # pile missing from stacks[] (none seen so far): rebuild from instances
            rebuilt += 1
            groups.append(dict(tag=f"S{sid}", stack_id=int(sid), arrangement=mem[0]["arrangement"], members=sorted(int(i["instance_id"]) for i in mem)))
    return ids, groups, dict(rebuilt_piles=rebuilt, n_instances=len(lab["instances"]))


def groups_rt230(fr):
    D = fr["dir"]; vid = fr["key"]
    m = json.load(open(f"{D}/meta/{vid}.json"))
    ids = cv2.imread(f"{D}/ids/{vid}.png", cv2.IMREAD_UNCHANGED); assert ids is not None and ids.dtype == np.uint16
    info = {t["name"]: t for t in m["tools"]}
    fans = [(i, np.array(f["pivot_world"], float)) for i, f in enumerate((m.get("layout") or {}).get("fans") or []) if f.get("mode") == "flat"]

    def group_of(t):                                   # = traygen/caly/colsr_pretrain/colsr_labels.py process_view.group_of
        if t.get("edge_group") is not None:
            return t["edge_group"]
        if t.get("band") == "fan" and fans:
            return f'fan{min(fans, key=lambda f: np.linalg.norm(np.array(t["location"][:2]) - f[1][:2]))[0]}_flat'
        return None
    gm = collections.OrderedDict(); other = collections.defaultdict(list); singles = []
    for st in m["segments"]["tools"]:
        k, t = int(st["id"]), info[st["name"]]; g = group_of(t)
        if st["class_name"] == COUNTED_CLASS:
            if g is None: singles.append(k)
            else: gm.setdefault(g, []).append(k)
        elif g is not None:
            other[g].append({"id": k, "class": st["class_name"], "archetype": st["archetype"]})

    def arr_of(g):
        return "FAN_FLAT" if g.endswith("_flat") else "FAN_EDGE" if g.startswith("fan") else "ROW_EDGE" if g.startswith("row") else "GROUP"
    groups = [dict(tag=g, stack_id=g, arrangement=arr_of(g), members=sorted(mem), other_tools=other.get(g, [])) for g, mem in gm.items()]
    groups += [dict(tag=f"L{k}", stack_id=f"single{k}", arrangement="SINGLE", members=[k], other_tools=[]) for k in sorted(singles)]
    orphan_other = sum(len(v) for g, v in other.items() if g not in gm)
    return ids, groups, dict(rebuilt_piles=0, n_instances=len(m["segments"]["tools"]), orphan_other_groups=orphan_other)


def dt_point(ids, k, bb):
    x0, y0, x1, y1 = bb
    sub = np.zeros((y1 - y0 + 2, x1 - x0 + 2), np.uint8)
    sub[1:-1, 1:-1] = ids[y0:y1, x0:x1] == k
    d = cv2.distanceTransform(sub, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    j = int(np.argmax(d)); yy, xx = divmod(j, d.shape[1])
    return [x0 + xx - 1 + 0.5, y0 + yy - 1 + 0.5], float(d.flat[j])


def process_frame(fr):
    try:
        ids, groups, info = (groups_rt230 if fr["dataset"] == "rt230" else groups_stackgen)(fr)
        h, w = ids.shape; wr, hr = png_wh(fr["rgb"]); assert (wr, hr) == (w, h), (fr["frame_id"], (wr, hr), (w, h))
        area = np.bincount(ids.ravel(), minlength=1)
        # per-instance bbox of the visible mask (exclusive max)
        boxes = {}
        nz = np.flatnonzero(area); nz = nz[nz > 0]
        if len(nz):
            ys, xs = np.nonzero(ids); v = ids[ys, xs]
            order = np.argsort(v, kind="stable"); v, ys, xs = v[order], ys[order], xs[order]
            starts = np.searchsorted(v, nz); ends = np.searchsorted(v, nz, side="right")
            for k, s, e in zip(nz, starts, ends):
                boxes[int(k)] = (int(xs[s:e].min()), int(ys[s:e].min()), int(xs[s:e].max()) + 1, int(ys[s:e].max()) + 1)
        rows, skipped = [], []
        for g in groups:
            mem = g["members"]; vis = [int(area[k]) if k < len(area) else 0 for k in mem]
            row = dict(uid=f'{fr["frame_id"]}#{g["tag"]}', dataset=fr["dataset"], frame_id=fr["frame_id"], split=fr["split"], stack_id=g["stack_id"],
                       count=len(mem), count_visible=sum(a >= MIN_VIS for a in vis), arrangement=g["arrangement"], members=mem)
            if row["count_visible"] == 0:
                skipped.append(dict(uid=row["uid"], count=len(mem), max_vis_px=max(vis), arrangement=g["arrangement"])); continue
            bb = [boxes[k] for k, a in zip(mem, vis) if a > 0]
            X0, Y0 = min(b[0] for b in bb), min(b[1] for b in bb); X1, Y1 = max(b[2] for b in bb), max(b[3] for b in bb)
            side = ROI_SCALE * max(X1 - X0, Y1 - Y0) + ROI_PAD; cx, cy = (X0 + X1) / 2, (Y0 + Y1) / 2
            row["roi"] = [round(cx - side / 2, 2), round(cy - side / 2, 2), round(cx + side / 2, 2), round(cy + side / 2, 2)]
            pts, pids, dts = [], [], []
            for k, a in zip(mem, vis):
                if a >= MIN_VIS:
                    p, dv = dt_point(ids, k, boxes[k]); pts.append(p); pids.append(k); dts.append(round(dv, 2))
            row.update(points=pts, point_ids=pids, point_dt=dts, member_vis_px=vis, vis_bbox=[X0, Y0, X1, Y1])
            if "other_tools" in g: row["other_tools"] = g["other_tools"]
            rows.append(row)
        return dict(frame_id=fr["frame_id"], width=w, height=h, rows=rows, skipped=skipped, info=info)
    except Exception as e:
        import traceback
        return dict(frame_id=fr["frame_id"], error=repr(e), tb=traceback.format_exc())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=20); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if os.path.exists(f"{OUT}/READY") and not a.force:
        sys.exit("index/READY exists: the index is frozen (other agents consume it)")
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    frames, excluded = list_frames()
    print(f"{len(frames)} frames listed ({time.time() - t0:.1f} s); out excluded {len(excluded)}", flush=True)
    with Pool(a.workers, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        res = list(pool.imap(process_frame, frames, chunksize=4))
    errs = [r for r in res if "error" in r]
    for r in errs[:10]: print("ERROR", r["frame_id"], r["tb"])
    if errs: sys.exit(f"{len(errs)} frame errors")
    print(f"processed in {time.time() - t0:.1f} s", flush=True)
    frows, srows, skipped = [], [], []
    for fi, (fr, r) in enumerate(zip(frames, res)):
        assert r["frame_id"] == fr["frame_id"]
        frows.append(dict(frame_id=fr["frame_id"], dataset=fr["dataset"], rgb=fr["rgb"], width=r["width"], height=r["height"], split=fr["split"],
                          key=fr["key"], seed=fr["seed"], n_stacks=len(r["rows"]), field_dir=f'{H}/colsr_fusion/fields/{fr["dataset"]}/{fr["key"]}'))
        for s in r["rows"]:
            s = dict(s); s["frame_idx"] = fi
            srows.append({k: s[k] for k in ("uid", "dataset", "frame_id", "frame_idx", "split", "stack_id", "count", "count_visible", "arrangement",
                                            "members", "roi", "points") if k in s} | {k: v for k, v in s.items() if k not in
                                            ("uid", "dataset", "frame_id", "frame_idx", "split", "stack_id", "count", "count_visible", "arrangement", "members", "roi", "points")})
        skipped += [dict(x, frame_id=fr["frame_id"], dataset=fr["dataset"]) for x in r["skipped"]]
    assert len({s["uid"] for s in srows}) == len(srows)
    # stats
    st = {"frames": {}, "stacks": {}, "count_hist": {}, "count_visible_hist": {}, "arrangement": {}, "skipped_all_invisible": {},
          "skipped_detail": {"zero_px": sum(x["max_vis_px"] == 0 for x in skipped), "lt_min_vis": sum(0 < x["max_vis_px"] < MIN_VIS for x in skipped)},
          "out_excluded_tipfix": excluded, "rebuilt_piles": sum(r["info"]["rebuilt_piles"] for r in res),
          "rt230_orphan_other_tool_groups": sum(r["info"].get("orphan_other_groups", 0) for r in res),
          "rt230_stacks_with_other_tools": sum(1 for s in srows if s.get("other_tools")),
          "rt230_other_tools_total": sum(len(s.get("other_tools", [])) for s in srows),
          "points_total": sum(len(s["points"]) for s in srows), "min_vis_px": MIN_VIS, "roi_rule": f"side = {ROI_SCALE}*max(w,h)+{ROI_PAD} of the union visible bbox, centred",
          "coords": "continuous px, pixel (i,j) spans [i,i+1)x[j,j+1); roi edges in that frame; points = pixel centres (index+0.5)"}
    for ds in ORDER:
        F = [f for f in frows if f["dataset"] == ds]; S = [s for s in srows if s["dataset"] == ds]
        st["frames"][ds] = dict(collections.Counter(f["split"] for f in F), total=len(F))
        st["stacks"][ds] = dict(collections.Counter(s["split"] for s in S), total=len(S))
        st["count_hist"][ds] = dict(sorted(collections.Counter(s["count"] for s in S).items()))
        st["count_visible_hist"][ds] = dict(sorted(collections.Counter(s["count_visible"] for s in S).items()))
        st["arrangement"][ds] = dict(collections.Counter(s["arrangement"] for s in S).most_common())
        st["skipped_all_invisible"][ds] = sum(x["dataset"] == ds for x in skipped)
    st["totals"] = dict(frames=len(frows), stacks=len(srows), skipped=len(skipped))
    st["wall_s"] = round(time.time() - t0, 1)

    def wj(p, rows):
        tmp = p + ".tmp"
        with open(tmp, "w") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
        os.replace(tmp, p)
    wj(f"{OUT}/frames.jsonl", frows); wj(f"{OUT}/stacks.jsonl", srows); wj(f"{OUT}/skipped.jsonl", skipped)
    json.dump(st, open(f"{OUT}/stats.json", "w"), indent=1)
    print(json.dumps({k: st[k] for k in ("frames", "stacks", "skipped_all_invisible", "totals")}, indent=1))
    print(f"wrote {len(frows)} frames, {len(srows)} stacks, {len(skipped)} skipped in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
