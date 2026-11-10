"""failrep.py — 0.4.2d: when the operator's spoken total differs from a final machine count, write a failure report:
fail_reports/<time>_m<machine>_o<operator>/report.md + sheet.jpg (each island crop as the hinge head saw it, with its boxes and scores)."""
import json, os, time, cv2, numpy as np

def write(run_dir, s, op_n, reads, log=print):
    try:
        m = int(s["total"]); tag = time.strftime("%H%M%S") + f"_m{m}_o{op_n}"; d = os.path.join(run_dir, "fail_reports", tag); os.makedirs(d, exist_ok=True)
        isl = [e for e in s.get("islands", []) if not e.get("other")]; frames = [os.path.basename(r["frame"])[:-4] for r in reads]; ft = [r["total"] for r in reads]
        HX = {}
        p = os.path.join(run_dir, "hinge_new.jsonl")
        if os.path.exists(p):
            for l in open(p):
                j = json.loads(l)
                if j["frame"] in frames: HX[(j["frame"], j["island"])] = j
        why = []
        if any(t == 0 for t in ft) and any(t > 0 for t in ft): why.append(f"Empty read: reads were {ft}; one frame found no island.")
        nr = len(reads)
        for i, e in enumerate(isl):
            k = i + 1; hr = e.get("hinge_new_reads") or []; seen = e.get("n_seen", nr)
            if seen < nr: why.append(f"Island {k}: seen in {seen} of {nr} reads; it may have been dropped or merged in the others.")
            if len(hr) > 1 and max(hr) - min(hr) >= 2: why.append(f"Island {k}: hinge reads disagree {hr}; the head was unsure on this stack.")
            if e.get("tips") is not None and e.get("hinge_new") is not None and abs(e["tips"] - e["hinge_new"]) >= 2: why.append(f"Island {k}: hinge {e['hinge_new']} vs tips {e['tips']}.")
        if any(r.get("hand_tag") for r in reads): why.append("A hand was tagged in at least one read.")
        weak = 0
        for (f, j), x in HX.items():
            if f == frames[-1]: weak += sum(1 for b in x.get("boxes", []) if b[4] < 0.5)
        if weak: why.append(f"{weak} weak hinge box(es) scored 0.40-0.50 on the last read: likely a double box on one tool.")
        diff = m - op_n
        why.append(("Machine is HIGH by %d: most likely a hinge split into two boxes (double) or a non-tool counted." if diff > 0 else "Machine is LOW by %d: most likely hidden hinges (one tool under another), two touching hinges read as one, or an island missed.") % abs(diff))
        L = [f"# Count mismatch {time.strftime('%Y-%m-%d %H:%M:%S')}", "", f"Machine {m}, operator {op_n}, difference {m - op_n:+d}.", "", "## Likely causes (automatic, check the sheet)", ""] + [f"- {w}" for w in why] + ["", "## Islands (left to right as shown)", "", "| island | shown | hinge reads | tips | old count | seen in reads |", "|---|---|---|---|---|---|"]
        L += [f"| {i+1} | {e.get('count_shown', e.get('count'))} | {e.get('hinge_new_reads')} | {e.get('tips')} | {e.get('est_today')} | {e.get('n_seen', nr)} of {nr} |" for i, e in enumerate(isl)]
        L += ["", f"Read totals {ft}; frames {frames}."]
        open(os.path.join(d, "report.md"), "w").write("\n".join(L) + "\n")
        T = []
        for (f, j), x in sorted(HX.items()):
            if f != frames[-1]: continue
            c = os.path.join(run_dir, "count_crops", f"{f}_i{j}_hx.jpg")
            a = cv2.imread(c) if os.path.exists(c) else None
            if a is None: continue
            for b in x.get("boxes", []):
                col = (0, 200, 255) if b[4] >= 0.5 else (0, 0, 255); cv2.rectangle(a, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2); cv2.putText(a, f"{b[4]:.2f}", (int(b[0]), max(10, int(b[1]) - 3)), 0, .4, col, 1)
            z = 600 / a.shape[0]; T.append(cv2.resize(a, None, fx=z, fy=z))
        fr = cv2.imread(reads[-1]["frame"]) if os.path.exists(reads[-1]["frame"]) else None
        if fr is not None: T.insert(0, cv2.resize(fr, (int(600 * fr.shape[1] / fr.shape[0]), 600)))
        if T: cv2.imwrite(os.path.join(d, "sheet.jpg"), np.hstack([cv2.copyMakeBorder(t, 0, 0, 0, 8, cv2.BORDER_CONSTANT) for t in T]), [cv2.IMWRITE_JPEG_QUALITY, 88])
        log(f"mismatch report: machine {m}, operator {op_n} -> fail_reports/{tag}"); return d
    except Exception as ex:
        log(f"mismatch report failed: {type(ex).__name__}: {ex}"[:160])
