# Box: known issues and what was verified

## Verified on the Thor (2026-11-09, loopback test ports, no camera)

Both runs used a portal (`offload.portal`) on `127.0.0.1:8770/8771` with a file source: a 30 s H.264 1080p clip that loops one still frame (`testdata/frame_live.png`), so the tray never moves. Results were logged at the edge's own accept decision (`EdgeGateway.on_result`) or at the worker's ACK handler.

| Run | Engine | Edge results | Vote | Edge held | Health |
|---|---|---|---|---|---|
| Unboxed (`unboxed.sh`, branch `9c5857b`), 120 s | native `tv-engine` :8781 | 54 ACKs, 53 accepted (1 during a reconnect) | provisional ×2 → final with CHECK on 2 islands → re-reads resolved → HOLD heartbeats ~1 s | 4 islands, tracks 1–4, shown [4, 8, 10, 8], count 30 | ok (connected, feed ready) |
| Boxed (`holomed-box:869dd5a` on `holomed-tvbox:v1` = d40542e, `compose.yaml`, engine :8783), ~170 s | in the box | 120 results, 120 accepted | first provisional ~32 s after start (engine warm-up), final with CHECK on island 3 (10, 9, 10) → resolved after 2 extra reads → HOLD | shown [4, 8, 10, 8], count 30, tracks 1–4 | container healthy, 0 restarts, `preflight --health` ok |
| Boxed (`holomed-box:667b5ff` on `holomed-tvbox:v1` = 1a2bf5d, gated-island pairing fix), ~75 s | in the box | 29 results, 29 accepted | engine `/health` ready (warm-up 28 s); provisional ×2 → final with CHECK on island 3 (10, 9, 9) → resolved after 1 extra read → HOLD | shown [4, 8, 9, 8], count 29, tracks 1–4 | container healthy, 0 restarts, `preflight --health` ok |
| Boxed + crash test (`holomed-box:77bdfdc` on `holomed-tvbox:v1` = 4b528a0), 150 s | in the box; its `live_loop` child killed at 31 s, right after the first provisional | 45 results, 41 accepted (the 4 rejected are empty records at link reconnects) | engine exited 3 → supervisor restarted it in place after 2 s (worker kept its link, container not restarted) → ready again after 24.6 s → next read reached the edge 33 s after the kill → the same count went on: provisional, final with CHECK, resolved at 84.6 s. Two worker-link drops later (~96 s, ~114 s) each restarted the count, which settled again | shown [4, 8, 10, 8], count 30, tracks 1–4 | container healthy, 0 restarts; the end-of-run `preflight --health` caught a drop (`ptz5x: worker disconnected`) |

Every record carried `mask_model = engine_trayvision_tv_h229a` although the edge asked for `seg7_432` (the box's default model), and `counter_heads = engine_trayvision_vote3`. Engine time ~4.0 s per read.

Not yet run: anything with the live camera (tasks 19–20 wait for the camera choice).

## 1. Video vs still: counts on compressed video differ from the PNG

On `frame_live.png` itself the engine reads 29 (islands 4, 9, 8, 8). On the H.264 copy of the same frame (CRF 18, decoded by the worker) the engine's own per-read totals are 29–31 (`count.frame_totals` e.g. [30, 29, 30]); one island reads 9 or 10. With engine d40542e the vote settled that island at 10 (total 30); with 1a2bf5d (gated-island pairing fix) it settled at 9 (total 29, frame totals [30, 29, 29]). The harness reports what the engine reads; the remaining 9/10 flip comes from the lossy re-encode in front of the hinge counter.

Follow-up: measure count parity on real camera video (native 4K HEVC → worker decode → INTER_AREA to 1080p) against Sean's app on the same trays before calling the box path qualified. `tools/engine_probe.py --video <recording> --vote` and `--resample cubic` (bicubic vs the worker's INTER_AREA) are the tools for it. Same question as spec open question 3.

## 2. Worker link drops with SSLEOFError (~2 s reconnect)

Drops seen so far: unboxed run 2 in 120 s; boxed runs 0 in 170 s, 0 in 75 s, 2 in 150 s (the crash-test run). During the unboxed run the worker link dropped twice in 120 s: both ends saw a bare EOF on the TLS socket (edge `write failed: SSLEOFError` / `read failed: ConnectionError`, worker `link read failed: ConnectionError`), with no video-queue overflow logged. Each time the worker reconnected within ~2 s; the edge rotated the session, the feed reconfigured and the vote restarted (MOVING → READING) and settled on the same counts. The boxed run (~170 s) had no drop.

This matches the known concurrent-TLS issue on the worker socket (reader and writer threads on one `SSLSocket`) described in `deploy/cloud/sam31-rollout-2026-10-27.md`; the engine work does not touch the transport. Follow-up: a soak test (hours, real camera rate) counting reconnects, then a transport fix (e.g. one I/O thread per socket, or a lock around SSL reads and writes) if the rate matters. Cost while it happens: one count restart (~13 s to a new final) and a brief gap in results.
