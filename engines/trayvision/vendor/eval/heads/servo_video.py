"""servo_video.py — render the H50 servo proof video: the raw .129 recording with the servo log burnt in (step, target, OSD pose, measured view,
sharpness, detail gain) and an inset of the wide reference with the current view box, then a side-by-side section of the wide vs zoomed reads.
usage: python3 servo_video.py <raw.mp4> <rec_start.json> <servo_log.jsonl> <wide_ref_4k.jpg> <out.mp4> [--cards card1.jpg card2.jpg ...]"""
import argparse, json, cv2, numpy as np, bisect, subprocess, os, tempfile

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("raw"); ap.add_argument("start"); ap.add_argument("log"); ap.add_argument("wide"); ap.add_argument("out")
    ap.add_argument("--cards", nargs="*", default=[]); ap.add_argument("--card-secs", type=float, default=6.0); ap.add_argument("--fps", type=float, default=10.0)
    a = ap.parse_args()
    t0 = json.load(open(a.start))["wall"]; L = [json.loads(l) for l in open(a.log) if l.strip()]; L.sort(key=lambda d: d["wall"]); T = [d["wall"] for d in L]
    wide = cv2.resize(cv2.imread(a.wide), (320, 180)); W, H = 1280, 720
    tmp = tempfile.mkdtemp(); out_raw = os.path.join(tmp, "v.mp4")
    vw = cv2.VideoWriter(out_raw, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, H))
    cap = cv2.VideoCapture(a.raw); src_fps = cap.get(cv2.CAP_PROP_FPS) or 10.0; step = max(1, int(round(src_fps / a.fps))); i = 0
    last_view = None; last_pose = None; last_sharp = None; last_dg = None
    while True:
        ok, f = cap.read()
        if not ok: break
        i += 1
        if i % step: continue
        wall = t0 + i / src_fps; k = bisect.bisect_right(T, wall) - 1; d = L[k] if k >= 0 else {}
        for j in range(max(0, k - 40), k + 1):   # carry the latest known values forward
            e = L[j]
            if e.get("view"): last_view = e["view"]
            if e.get("pose"): last_pose = e["pose"]
            if e.get("Z") is not None and not e.get("pose"): last_pose = dict(Z=e["Z"], **({} if not last_pose else {"P": last_pose.get("P"), "T": last_pose.get("T")}))
            if e.get("sharp") is not None: last_sharp = e["sharp"]
            if e.get("detail_gain") is not None: last_dg = e["detail_gain"]
        fr = cv2.resize(f, (W, H)); ov = fr.copy(); cv2.rectangle(ov, (0, 0), (W, 70), (15, 15, 15), -1); fr = cv2.addWeighted(ov, 0.75, fr, 0.25, 0)
        stepname = d.get("step", "start").replace("_", " ")
        tgt = d.get("target", "")
        pose = f"P{last_pose.get('P','?')} T{last_pose.get('T','?')} Z{last_pose.get('Z','?')}" if last_pose else "pose: --"
        l1 = f"t+{wall - t0:5.1f}s  {stepname.upper()}  {tgt}"; l2 = f"OSD {pose}   sharp {last_sharp if last_sharp is not None else '--'}   "
        cv2.putText(fr, l1, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 220, 255), 2, cv2.LINE_AA); cv2.putText(fr, l2, (14, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        inset = wide.copy()
        if last_view:
            v = last_view; x0, y0 = int((v["cx"] - v["w"] / 2) * 320), int((v["cy"] - v["h"] / 2) * 180); x1, y1 = int((v["cx"] + v["w"] / 2) * 320), int((v["cy"] + v["h"] / 2) * 180)
            cv2.rectangle(inset, (x0, y0), (x1, y1), (0, 0, 255), 2)
        fr[H - 190:H - 10, W - 330:W - 10] = inset; cv2.rectangle(fr, (W - 330, H - 190), (W - 10, H - 10), (255, 255, 255), 1)
        cv2.putText(fr, "where the zoom camera looks (wide reference)", (W - 330, H - 196), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        vw.write(fr)
    for c in a.cards:
        im = cv2.imread(c); s = min(W / im.shape[1], H / im.shape[0]); im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)))
        canvas = np.full((H, W, 3), 18, np.uint8); y, x = (H - im.shape[0]) // 2, (W - im.shape[1]) // 2; canvas[y:y + im.shape[0], x:x + im.shape[1]] = im
        for _ in range(int(a.card_secs * a.fps)): vw.write(canvas)
    vw.release()
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", out_raw, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", a.out], check=True)
    print(a.out)

if __name__ == "__main__": main()
