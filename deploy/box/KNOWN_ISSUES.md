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

## 2. Worker link drops with SSLEOFError — fixed in `9a18536`

Symptom: every few minutes in the box runs (2 in 120 s unboxed, 2 in 150 s boxed) the worker link died with a bare EOF on both ends (edge `write failed: SSLEOFError` / `read failed: ConnectionError`, worker `link read failed: ConnectionError`), no queue overflow; the worker reconnected in ~2 s, the edge rotated the session and the vote restarted.

Root cause: both ends of the worker link use one `ssl.SSLSocket` from two threads (edge: `WorkerServer._serve` reader + `worker-writer`; worker: the read loop + `Outbox.write`). OpenSSL objects must not be used concurrently and CPython releases the GIL inside SSL_read/SSL_write; when a writer hits EAGAIN while the other thread is inside an SSL read, the shared connection state is misread and the link dies. Evidence:
- `tests/test_offload_tls_link.py::test_concurrent_reader_and_writer_with_full_socket_buffers` (small kernel buffers, slightly slow readers) with the pre-fix raw socket: fails 5/5 on the Thor (Python 3.12, OpenSSL 3.0.13) with the field signature — writer `SSLEOFError(8, 'EOF occurred in violation of protocol')` on a live connection, reader bare EOF or timeout; fails 3/3 on the Mac (writer `BlockingIOError`, the same family as the AGX note in `deploy/cloud/sam31-rollout-2026-10-27.md`).
- `tools/link_soak.sh` on the Thor with box-like traffic (`SOURCE=` the 1080p still clip, `ENGINE=reference`: a result plus a state message per frame while video flows the other way), loopback test ports, CPU only:

| Code | Duration | Engine reads | Mid-run link drops |
|---|---|---|---|
| before (`d0cbd10`) | 601 s | 5,669 | 33 (one every ~18 s) |
| after (`9a18536`) | 901 s | 10,402 | 0 |

  (Each run's last edge `read failed`/`write failed` and the worker's last `read failed` are the worker stopping at `--duration`; the light synthetic soak, 960x540 video and tiny results, showed 0 drops even before the fix.)

Boxed check with the fix (`holomed-box:8e262c7` on `holomed-tvbox:v1` = 4b528a0, isolated test box beside the live one: project `tvbox-test`, engine :8784, file-source portal on 127.0.0.1:8774/8775), 180 s: 0 link drops, 116 edge results / 116 accepted, vote provisional ×2 → final with CHECK on 2 islands → resolved → HOLD at [4, 8, 10, 8], container healthy, `preflight --health` ok.

Fix: `offload/protocol.SerializedTLS`, applied right after the handshake on both ends (`pinned_connect`, `WorkerServer._serve`): the socket becomes non-blocking and every SSL read/write runs under one per-connection lock, while `poll()` waits for the network outside it, so an idle blocked reader never holds up the writer. Timeouts keep the blocking-socket meaning; `shutdown()` wakes a waiting reader. Wire protocol, threads, queues, backpressure and newest-frame behaviour are unchanged. The viewer links already use one I/O thread per client and are untouched. Same transport as the H100 worker and the AGX portal: they get the fix with their next build from this branch.
