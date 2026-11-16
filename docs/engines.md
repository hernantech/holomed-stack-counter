# Inference engines (`holomed-engine/1`)

An engine is a separate process on the worker host that runs someone else's model stack (TrayVision today, the needle box next) behind a small loopback HTTP contract. The worker sends it raw frames and turns its answers into the same update records the edge already validates and the Mac/iPad/Android clients already draw. Full design: `designs/engine_contract_spec.md` in the holomed workspace. Code: `offload/engines.py`; reference engine: `engines/reference/server.py`.

## Wiring

```
HOLOMED_ENGINES=trayvision=http://127.0.0.1:8781,needle=http://127.0.0.1:8782
HOLOMED_ENGINE_TIMEOUT_S=60        # optional, per /infer request
```

- Names match `[a-z][a-z0-9]{0,31}` (no underscore), are unique and not `campaign`; at most 8 engines.
- URLs are `http://` on `127.0.0.1`, `localhost` or `::1` with an explicit port and nothing else. A bad entry stops the worker at start, so camera pixels never leave the host. Requests bypass system proxies.
- Unset or empty means no engines and no change in behaviour. `deploy/cloud/compose.yaml` passes both variables through with empty defaults.
- Mask-menu ids are `engine_<name>_<modelid>`, e.g. `engine_trayvision_tv_h229a`. Clients show the row's `label` and never parse ids.

## Contract summary

Optional additions: each counted instance may send boolean `count.held` and
`count.provisional`. The worker preserves them and maps true values to the legacy
`occluded` and `warmup` flags respectively. A response may carry `alerts`, at most
8 objects with `level` (`info`, `warn`, `alert`), `text` (1–240 characters), and
optional `id` (1–64 characters). Invalid optional fields are contract violations.
Vote records retain the alerts from the last read. An engine that sends none of
them is unaffected.

Every JSON body carries `"schema": "holomed-engine/1"`. Unknown keys are ignored on both sides.

| Call | Purpose |
|---|---|
| `GET /models` | `engine.name` (must equal the configured name), `engine.version`, and `models[]`: `id`, `label`, `task` (`segmentation`/`classification`/`count`), `input.accepts` (exact `[w, h]` sizes, `color: bgr8`), `classes`, `counting.per_instance`/`counting.image`, `enabled`, `reason`, `qualification`. |
| `GET /health` | `ready`, `error` required; `device`, `models`, `warmup_s`, `log_tail`, ... are passed through (trimmed) into worker state. Must answer in < 2 s even mid-frame. |
| `POST /infer` | Body = raw `h*w*3` uint8 BGR bytes. Headers: `X-Model-ID`, `X-Frame-Identity`, `X-Frame-Width`, `X-Frame-Height`. One request at a time; a concurrent one gets 503 `inference_busy`. |

`/infer` returns `model_id` and `frame_identity` echoed, `metadata.coordinate_space: "input_pixels"` with `metadata.input_wh` equal to the sent size, `instances[]` (`id`, `class_name`, optional `class_id`, `score` in [0, 1] and never null, `xyxy`, `polys`, optional `centre`/`area`, `count: {value: int|null, source}` when per-instance counting, free-form `attrs`), image `count: {value, kind}` when image counting, and `timings_ms`. NaN/Infinity anywhere, a mismatch, or a body over 16 MB rejects the whole response.

Errors are `{"error": code, "detail": text}`. 503 (`not_ready`, `inference_busy`), 500 and other 5xx, refused connections and timeouts are retryable: the feed stays up, the reason shows in state, and a newer frame is tried after 2 s or the engine's `Retry-After` (1–30 s). 4xx (`unknown_model`, `bad_frame_size`, `bad_request`, `not_found`) and contract violations are hard errors until settings change.

## What the worker does with a response

- Sends the frame as is when its size is in `accepts`, otherwise `INTER_AREA`-downscales to the largest accepted size with the same aspect ratio. It never upscales: a 720p feed on a 1080p-only model is refused with a message to pick the Native or 1080p forwarding profile.
- Rescales coordinates to the 1920×1080 overlay grid and gives each island a stable `track` (IoU, then centre distance; reset on every reconfigure).
- With the counter on, every counted instance becomes a legacy-shaped `stacks[]` row (`track`, `shown`, `pool`, `polys`), so deployed clients draw the outline, count pill and panel row with no client change. The image total goes to `record.count`. With the counter off, only `instances[]` are sent.
- Pause/Off and masks-off send no requests. The engine process lifecycle is outside the worker.

## Engine-only worker (the box)

`HOLOMED_WORKER_MODE=engines` makes the worker serve engine models only: the menu lists the engine rows, and modelzoo, the campaign catalog, torch and ONNX Runtime are never touched (the worker half needs only `offload/` + numpy + PyAV + OpenCV). `HOLOMED_ENGINE_DEFAULT_MODEL=engine_<name>_<model>` is served when the edge asks for something this worker cannot serve (an unmodified edge starts on `seg7_432`); `runtime.note` says so and records carry the served id. Optional on the edge: `HOLOMED_DEFAULT_MASK_MODEL` starts feeds on the engine id directly. Packaging and the Thor run: `deploy/box/README.md`.

## Multi-read vote (optional, per model)

A model opts in with `counting.vote` in `/models` (and optionally `scene.polygon`, normalised 0..1):

```json
"counting": {"per_instance": true, "image": true,
             "vote": {"reads": 3, "interval_s": 1.0, "match": 0.08, "floor": 1,
                      "fixed_sources": ["namer_other"], "recheck": {"equal": 3, "cap": 9}}},
"scene": {"polygon": [[0.06, 0.04], [0.95, 0.05], [0.94, 0.97], [0.05, 0.96]]}
```

With the counter on, the worker (`offload/engine_vote.py`) then runs Sean's count procedure: a stillness gate inside the polygon starts one count per still period (1 s still); the newest frame is read `reads` times at least `interval_s` apart; islands are matched across reads and voted (mode, else round-half-up median, at least `floor`; `fixed_sources` are labels, not measurements); islands whose reads disagreed are re-read until the last `equal` values agree or `cap` extra reads; then no engine calls until the scene moves. Records use flags deployed clients already render: `warmup: true` while reading (amber "settling"), `confirmed: false` + `check: open|unresolved` for CHECK islands, `check: resolved` once settled; `count.kind` is `provisional` or `vote`; heartbeats (`engine.vote.heartbeat`) repeat the last record once a second so nothing goes stale. An island read with `count.value: null` is a missing read for that island, never a value or the floor: the stack carries `null_reads`, an island with no counted read shows "–" (`shown: null`), and `count.value` stays null (with `unknown_islands`) rather than summing an unknown as 1. A bad `vote` or `scene` block disables that row with the reason. `HOLOMED_ENGINE_VOTE=off` forces single reads; `HOLOMED_VOTE_STILL_ENERGY` (2.0) and `HOLOMED_VOTE_STILL_S` (1.0) tune the gate. Optional `/infer` field `engine: {name, version}`: a new version mid-count restarts the count and refreshes the catalog.

## Needle models

Two needle models have been served under the engine name `needlebox`. They use the same contract fields and mean
different things, so they have different ids; neither is ever served under the other's id. A feed that still asks for
an id its engine no longer serves gets an error that names the ids it does serve, and stays on that error until
another model is picked.

| | `needle_count` (needlebox v1.3 product, v1.4 door) | `needle_count_v135` (needlebox v1.35, `engines/needlebox`) |
|---|---|---|
| Menu id, label | `engine_needlebox_needle_count`, "Needle box count (needlebox v1.4)" | `engine_needlebox_needle_count_v135`, "Needlebox v1.35 · visible count" |
| The count | The permanent record of a case: a cell once confirmed stays counted, the count never goes down | The occupied cells visible in this frame; each one counts 1 |
| A needle covered by a hand | Still counted (remembered) | Not counted. The detector's class 0 (`empty` in `metadata.needlebox.cells`) means "no visible needle": an empty cell and a covered cell both get it, and the answer does not tell them apart |
| Lattice slots with no detection | Not reported | State `not_visible` in `metadata.needlebox.cells`, counted in `metadata.needlebox.cells_not_detected`. This is not a measure of occlusion: a covered cell is normally read as class 0 and does not add to it |
| Box not found | The last count for 10 s (`count.kind: carried`, instance `count.held: true`), then null | `count.value: null`, `count.kind: unknown`, no instances. `metadata.needlebox.raw_count` (0) is a diagnostic, not a count |
| `count.kind` | `fresh`, `carried`, `none` | `visible`, `unknown` |
| An empty box that is found | 0 | 0 (`visible`) |
| `count.held`, `count.provisional` | Used (carried count; first three looks) | Always false |
| Classes | `needle_box`, `needle`, `needle_removed`, `check` | `needle_box`, `needle` |
| `alerts` | Removed needle (`alert`), detector and cross-check disagree (`warn`) | None |
| State kept between frames | Per case (`X-Case-ID`) or stream; "New box" starts a new record | None. `X-Case-ID` is ignored and no action is offered |
| Kernel cross-check | Background, every Nth look | None |
| Cell instance ids | Printed cell numbers once the kernel anchored them | Lattice slots 1..40 of the fitted grid, not the printed cell numbers: the half-turn of the grid is not resolved. `metadata.needlebox.numbering_ok` only says the fit spans 4 columns and 10 rows. The display draws cells without numbers |
| Looks | At most two per second; other calls get the last answer again | Every call is its own look |
| 4K input | Resized to 1080p (Lanczos) by the engine | Read natively |

How a client or a harness can tell: the menu row's id, `engine_version` (`v1.35`), `artifacts.count_mode`
(`framewise_visible`) and `artifacts.count_memory` (`none`), and its `qualification.reason`, which the model picker
shows; in a record, `mask_model`, `engine.version`, `engine.model_id`, `count.kind` and
`engine.metadata.needlebox.count_mode`. On screens the worker's display (`offload/display.py`) reads "Visible needles",
notes lattice slots with no detection and a box that is not found, offers no "New box", and carries the model notice
`needlebox-v135-visible-count` (`docs/display.md`, "Model notices"). A harness that needs a count that survives a hand
over the box has to keep it itself; this engine will not.

Running it: `engines/needlebox/README.md`.

## Adding an engine

1. Run it as its own process on the worker host, listening on `127.0.0.1:<port>`, implementing the three calls above. `engines/reference/server.py` (stdlib only) is a complete minimal example: `python -m engines.reference.server --port 8799`.
2. Pick a name, add `name=http://127.0.0.1:<port>` to `HOLOMED_ENGINES`, restart the worker. The models appear in the mask menu after the campaign rows; a down engine shows as a disabled "(offline)" row.
3. Check it against the contract before pointing a feed at it: `HOLOMED_ENGINES=name=http://127.0.0.1:<port> python tools/engine_probe.py --frame some_1080p.png` prints the catalog, health, one validated record and the per-island counts.
4. Replay a clip the way the worker paces it: `tools/engine_probe.py --video clip.mp4 [--vote]`.
5. Tests: `python -m pytest -q tests/test_engine_bridge.py tests/test_engine_tracker.py tests/test_engine_vote.py tests/test_box_entrypoint.py` (no GPU).

### Case identity

Every inference request carries `X-Case-ID`, an opaque per-feed case identifier
that engines may ignore. A new value means a new box or case. The worker keeps
it across configure calls, sessions and link drops, replacing it on "New box"
or after 30 minutes without calls (`HOLOMED_CASE_IDLE_S`, default 1800 seconds).
The identity is in worker process memory; a worker restart starts a new case.

### Optional actions

A model may list up to four `actions` using the action schema in `docs/display.md`,
with ids at most 48 characters. Invalid action lists are ignored with a warning;
the model remains usable. The worker prefixes these ids with `engine.` in its
display and checks enabled state and the offered input before forwarding.

`POST /action` accepts JSON `{"schema":"holomed-engine/1","model_id":"...",
"action":"...","value":12}` (`value` is optional) and the `X-Case-ID` header.
It returns `{"schema":"holomed-engine/1","ok":true,"message":"done"}`;
`message` is optional, at most 200 characters, and explains refusals with
`ok:false`. This endpoint is optional (404 means unsupported). It may arrive
while `/infer` is in flight and must answer within 2 seconds, like `/health`.

### Feed-independent display source

`HOLOMED_GLOBAL_DISPLAY_FILE` optionally names a worker-local JSON file containing
a state-scope display from `docs/display.md`. It is re-read by the worker's health
hook, published when changed and replayed after reconnect; a missing, unreadable
or invalid file clears it (invalid content is logged). With the variable unset
there is no global display. Both camera-side and worker-local viewers see it on
every feed. This is an interim source until the rule layer exists: its buttons
currently answer "no handler for this action".
