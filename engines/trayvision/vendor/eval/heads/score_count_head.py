"""score_count_head.py — second-opinion scoring of a per-island count classifier against the decomposer on the harness islands.
Runs the head locally (CPU is fine: ~1.5k crops) on heads/harness_islands/, joins manifest.csv (gt_n, pred_<tag>), and reports:
per-bin exact for head vs decomposer, MAE, the agreement matrix, and the product rule "auto-accept only when head == decomposer":
exact / flagged / silently-wrong, per bin, on islands WITH GT. Islands without GT (stage-1 blobs with no tool) are reported separately
(the head has no 0 class — it must never be asked about them; that's stage 2's job).
  python3 heads/score_count_head.py --weights <best.pt> [--tag islands_B12_mnms05] [--imgsz 512] [--out heads/results/<name>]"""
import argparse, csv, json, os, collections
import torch; torch.backends.mps.is_available = lambda: False
from ultralytics import YOLO
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--weights", required=True); ap.add_argument("--tag", default="islands_B12_mnms05"); ap.add_argument("--imgsz", type=int, default=512)
ap.add_argument("--out", default=None); ap.add_argument("--islands", default="harness_islands", help="crop folder under heads/ (harness_islands or harness_islands_sam3)"); ap.add_argument("--conf", type=float, default=0.0, help="min head top-1 prob to count as an opinion; below → flag"); a = ap.parse_args()
out = a.out or os.path.join(HERE, "results", os.path.basename(os.path.dirname(os.path.dirname(a.weights))) or "head"); os.makedirs(out, exist_ok=True)
D = os.path.join(HERE, a.islands); man = list(csv.DictReader(open(os.path.join(D, "manifest.csv")))); pk = f"pred_{a.tag}"
m = YOLO(a.weights); names = m.names; files = [os.path.join(D, r["file"]) for r in man]; probs = {}
for i in range(0, len(files), 32):
    for r in m.predict(files[i:i+32], imgsz=a.imgsz, device="cpu", verbose=False):
        p = r.probs.data.tolist(); probs[os.path.basename(r.path)] = p
BIN = lambda n: "1" if n == 1 else "2-3" if n <= 3 else "4-5" if n <= 5 else "6-10" if n <= 10 else "11+"
rows = []; S = collections.defaultdict(lambda: collections.Counter())
for r in man:
    p = probs[r["file"]]; top = max(range(len(p)), key=lambda i: p[i]); head = int(names[top]); conf = p[top]
    gt = int(r["gt_n"]) if r["gt_n"] else None; dec = int(r[pk]) if r[pk] else None
    rows.append({"file": r["file"], "gt": gt, "dec": dec, "head": head, "head_conf": round(conf, 4), "p": [round(x, 4) for x in p]})
    if gt is None: S["noGT"]["n"] += 1; S["noGT"][f"head={head}"] += 1; continue
    b = BIN(gt); agree = (head == dec) and conf >= a.conf
    for k in (b, "ALL"):
        c = S[k]; c["n"] += 1; c["head_exact"] += head == gt; c["dec_exact"] += (dec == gt); c["head_ae"] += abs(head - gt); c["dec_ae"] += abs((dec or 0) - gt)
        c["agree"] += agree
        if agree: c["auto_exact" if head == gt else "silent_wrong"] += 1
        else: c["flagged"] += 1
        c["head_over"] += head > gt; c["head_under"] += head < gt
json.dump(rows, open(os.path.join(out, "rows.json"), "w"))
L = [f"# count head vs decomposer ({a.tag}) on harness islands — weights {a.weights}, imgsz {a.imgsz}, conf≥{a.conf}", "",
     "| bin | islands | head exact | dec exact | head MAE | dec MAE | agree | auto-exact | flagged | silent-wrong | head over/under |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for k in ["1", "2-3", "4-5", "6-10", "11+", "ALL"]:
    c = S[k]; n = c["n"] or 1
    L.append(f"| {k} | {c['n']} | {100*c['head_exact']/n:.0f} % | {100*c['dec_exact']/n:.0f} % | {c['head_ae']/n:.2f} | {c['dec_ae']/n:.2f} | {100*c['agree']/n:.0f} % | {100*c['auto_exact']/n:.0f} % | {100*c['flagged']/n:.0f} % | **{100*c['silent_wrong']/n:.0f} %** | {c['head_over']}/{c['head_under']} |")
L += ["", f"Islands without GT (not scored; head has no 0 class): {S['noGT']['n']} — head said: " + ", ".join(f"{k}:{v}" for k, v in sorted(S['noGT'].items()) if k != 'n'),
      "", "Rule: auto-accept an island only when head top-1 == decomposer count; otherwise flag. 'silent-wrong' = both agree on a wrong number."]
open(os.path.join(out, "table.md"), "w").write("\n".join(L)); print("\n".join(L))
