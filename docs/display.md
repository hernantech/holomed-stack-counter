# Display list contract, version 1

This is the shared contract for workers, camera-side relays and the tablet app.
The JSON fixtures in `tests/fixtures/display/` are complete viewer-link messages.
The worker and camera side validate displays; tablets render them generically.
Without `display`, the existing `stacks[]` and `instances[]` behavior is unchanged.
An invalid display is dropped with a logged reason while its record still goes out.
The tablet's stale, paused and connection-lost treatment always remains in force.


Types: STATE = `ok|settling|check|held|unknown|alert`. LEVEL = `info|warn|alert`. COLOR = a STATE name, `c0`..`c7` (the tablet's eight class colours), or `#rrggbb`. LAYER_ID = `[a-z][a-z0-9_]{0,31}`. ACTION_ID = `[a-z0-9][a-z0-9_.-]{0,63}`. Lengths are in code points. Booleans are JSON booleans, numbers are finite. Unknown keys are allowed and ignored.

**(a) `display` in a result record** (the `labels` message relays the record, so the tablet reads `labels.display`). Encoded size at most 262144 bytes.

| Key | Value |
|---|---|
| `v` | `1` |
| `headline` | optional `{label: 1-40, value: 0-12, state: STATE, note?: 0-120}` |
| `shapes` | optional list, at most 400, at most 12000 points in total. Each `{kind: polygon\|box\|point, pts, color: COLOR, label?: 1-24, label_state?: STATE, layer?: LAYER_ID, dash?: bool}`. `pts` is a list of `[x, y]`, each within -8192..8192: polygon 3-256 points, box exactly 2 (opposite corners), point exactly 1. `layer` must be declared in `layers`. |
| `rows` | optional list, at most 64: `{id: 1-64, title: 1-60, value: 0-12, state: STATE, note?: 0-160, details?: at most 6 of {label: 1-40, text: 0-120}}`; ids unique |
| `banners` | optional list, at most 4: `{id: 1-64, level: LEVEL, text: 1-200, notify?: bool}`; ids unique |
| `layers` | optional list, at most 8: `{id: LAYER_ID, title: 1-40, on: bool, note?: 0-100}`; ids unique |
| `actions` | optional list, at most 6: `{id: ACTION_ID, label: 1-28, confirm?: 1-160, enabled?: bool, input?: INPUT}`; ids unique |

INPUT is one of `{kind: "number", label?: 1-60, min?, max?, integer?: bool, value?}` (`min` not above `max`), `{kind: "text", label?: 1-60, max_len?: 1-120}`, `{kind: "choice", label?: 1-60, choices: 1-12 of {value: 1-64, label: 1-40}}`.

How the tablet draws it: present only when `display` is an object with `v == 1`, and then nothing is derived from `stacks[]`. `headline`: top of the Count tab, the Glance card, the Android keep-alive line. `shapes` in list order: polygon and box as outlines (dashed with `dash`), point as a filled dot; `label` is a pill above the shape (a small tag beside a point) with its border in `label_state`'s colour, else the shape's. `rows`: the Count panel, in order; `details` show with the Details chip. `banners`: over the video while present. `layers`: switches in the Layers tab, local to the tablet, starting at `on`; a shape with a switched-off `layer` is not drawn. `actions`: buttons under the rows. The tablet's own freshness tiers (stale, paused, connection lost) still grey and strike what is shown.

**(b) Feed-independent display**: key `display` at the top level of the `t:"state"` message, absent when there is none. Same objects, but only `v`, `headline`, `banners` (at most 4) and `actions` (at most 4); `shapes`, `rows`, `layers` are not allowed; at most 16384 bytes. Its banners are drawn above the record's. A banner with `notify: true`, in (a) or (b), raises one platform notification per (scope, banner id), where scope is the feed id or `global`.

**(c) Action command and reply** (viewer link):

```json
{"t": "cmd", "id": 41, "op": "action", "args": {"id": "vote.recount", "feed": "ptz5x"}}
{"t": "reply", "id": 41, "ok": true, "message": "Counting again"}
{"t": "reply", "id": 41, "ok": false, "error": "the worker did not answer"}
```

`args.id` is the action's id. `args.feed` is the `feed_id` of the `labels` message whose display listed the action, or `null` for an action from `state.display`. `args.value` is sent only for an action with `input`: a number (number), a string of at most 240 (text), or the chosen `value` (choice). `ok: true` means the active worker accepted the action; `message` (optional, at most 200) is shown as a toast, `error` as an error toast. The reply comes within 3 s.

**(d) Worker list**: `state.portal.workers`, absent on servers without it: a list of at most 8 `{id: 1-256, label: 1-60, state: active|idle|lost, note?: 0-120}`, ids unique, at most one entry not `idle`. `lost` is the chosen worker while it is not connected. To choose: `{"t":"cmd","op":"portal","args":{"worker":"<id>"}}`, answered like other `portal` commands (`ok` with `pending: true`, or `error`). The tablet shows the picker only for a non-empty list.

**Worker link (camera side and worker; not seen by tablets).** `hello` and `welcome` each gain `caps: ["display"]`; a side sends the new messages only to a peer that announced it. Camera side to worker: `{"type":"action","id":"<uuid>","feed_id":"<stream id>"|null,"action":"<ACTION_ID>","value":...}`. Worker to camera side: `{"type":"action_reply","id":..,"ok":bool,"message"?:..,"error"?:..}` and `{"type":"display","display":{...}|null}`.

**Fixtures** in `tests/fixtures/display/`, each one complete viewer-link message:

| File | Holds |
|---|---|
| `tv_final.labels.json` | `mask_model` `engine_trayvision_tv_h229a`; four stacks shown 4, 8, 9, null (third: `confirmed: false`, `check: "open"`, `reads: [9, 10, 9]`; fourth: `null_reads: 3`). Display: headline `Tray total` / `–` / `unknown`; rows `t1`..`t4` with values `4`, `8`, `9`, `–` and states `ok`, `ok`, `check`, `unknown`; third row note `Check: reads 9, 10, 9`, fourth `Could not be read`, both with `details`; one polygon per stack on layer `counted` with `label` = the row value and `label_state` = the row state; action `vote.recount` "Count again". |
| `tv_provisional.labels.json` | the same model; two stacks 4 and 8 with `warmup: true`; headline `Tray total` / `12` / `settling`, note `Read 1 of 3`; rows `settling`. |
| `needle.labels.json` | `mask_model` `engine_needlebox_needle_count`; one stack shown 34 with `occluded: true`, `held: true`, `polys: []`; record `alerts`. Display: headline `Needles` / `34` / `held` with a note; a dashed `box` with label `34`, `label_state: held`, layer `box`; `point` shapes: `ok` on layer `cells`, `alert` labelled `7` and `check` labelled `12` on layer `flags`; rows `needles` (34, held), `removed` (1, alert), `check` (1, check); banners `alert` "Needle removed from cell 7" with `notify: true` and `warn` "Detector and cross-check disagree on 1 cell"; three layers; action `case.new` "New box" with `confirm`. |
| `needle_v135.labels.json` | `mask_model` `engine_needlebox_needle_count_v135` (engine version `v1.35`); one stack shown 2, never `held`, `occluded` or `provisional`; `count.kind` `visible`; no record `alerts`. Display: headline and row `Visible needles` / `2` / `ok` with note `6 of 40 cells not detected`; a polygon labelled `2` on layer `box` and two `point` shapes on layer `cells`; one banner, the model notice `needlebox-v135-visible-count` (`info`, `notify: true`); no actions. The display equals what `offload/display.py` builds from the record. |
| `legacy.labels.json` | `mask_model` `seg7_432`, one stack shown 8, no `display`. |
| `global.state.json` | a `state` message with `display`: headline; banner `rule-1`, `alert`, `notify: true`; actions `rule.set_expected` (number input: label, `min: 0`, `max: 200`, `integer: true`, `value: 40`), `rule.note` (text, `max_len: 80`), `rule.mode` (choice of two, `enabled: false`). |
| `workers.state.json` | a `state` message whose `portal.workers` is `thor-box` (`active`, with `note`) and `h100` (`idle`, with `note`); no `display`. |

`–` is U+2013. Label records also carry the identity and renderer fields `P.validate_result` requires (`stream_id` `ptz5x`, a UUID `session_id`, `config_epoch`, `seq`, `capture_monotonic_us`, `v: 1`, `frame`, `uid`, `counter: true`, `counter_heads`, `n_inst`, `classes`, `t_ms`, `instances`), plus `t: "labels"` and `feed_id: "ptz5x"`. Between them the fixture displays use every key of the tables above.

## Decisions

- **Task boundary.** Task 1 provides `validate_display` and `validate_workers` only.
  Record validation/dropping/logging is integrated in Task 3, and action message
  validation in Task 6. `validate_display` and `validate_workers` return the same
  object they receive, without normalization, copying, or removal of unknown keys.
  Errors start with `display: ` or `workers: ` and name the failing field or bound.
  Only `record` and `state` are valid display scopes.
- **Sizes and unknown fields.** Encoded display size is measured by the existing
  protocol `_json`: compact separators, `ensure_ascii=True`, `allow_nan=False`,
  then UTF-8 encoding. This includes unknown keys and values. Unicode text lengths
  are Python/Unicode code points, while non-ASCII JSON escapes count toward the
  byte limit. Unknown keys are semantically ignored but preserved, and the whole
  display must still be JSON-serializable with finite numbers. No additional
  serialized byte cap is imposed on `validate_workers`; the enclosing state link
  message retains its existing limit.
- **Input semantics.** A number input's `min`, `max`, and prefilled `value` must be
  finite non-boolean numbers. Only `min <= max` is checked at schema validation;
  a prefill outside those bounds or fractional with `integer: true` is still a
  valid schema. Before sending, the tablet checks the submitted value against
  bounds and the integer flag, and the worker checks it again. Missing bounds
  mean unbounded; `integer` defaults to false; absent `value` means no prefill.
  Text `max_len` defaults to 120 code points (matching the tablet input struct).
  The action-command string ceiling of 240 is a transport limit, not permission
  to exceed the input's `max_len`. Choices are nonempty; choice values need not
  be unique because the table imposes no uniqueness requirement on them.
  Only fields of the selected input kind have semantics; other keys are ignored.
- **Optional fields.** An absent optional field is allowed; explicit `null` is
  rejected unless the contract expressly permits it (action feed, global-display
  clearing). Missing `enabled` defaults to true; missing `notify` and `dash`
  default to false. Missing arrays are empty. An unlayered shape is always shown.
  `label_state` is allowed without `label` but then has no visible effect.
- **Identifiers and colors.** Regexes match the entire identifier, including
  rejecting trailing newlines. Hex colors accept either case (including mixed case), matching Task 8's
  explicit `#A1b2C3` test; `#rrggbb` names the format, not a case restriction. Class
  colors are exactly `c0` through `c7`. Row, banner, layer and action ids are
  unique within their respective list, not across different lists or scopes.
- **Global action routing.** `args.feed` may be absent or `null` for a global
  action (Task 6 explicitly permits both); a feed action sends its labels
  `feed_id`. The worker link uses explicit `feed_id: null` for a global action.
  `args.value` is absent when no input is offered. Actions with `enabled: false`
  are displayed disabled. Worker-side replies use the originating request id;
  success means accepted, with effects shown by subsequent displays.
- **Fixture identity and coverage.** Every labels fixture includes
  `config_epoch: 0`, which the plan's fixture field summary omitted but
  `validate_result` requires. State fixtures are minimal complete viewer-link
  messages, not worker per-stream state objects accepted by `validate_state`.
  Geometry, tool names, ids and unspecified wording are illustrative. The
  fixtures collectively exercise every display key, not every possible enum
  value. Alert ids in the needle fixture include the example case id; a new
  case must use fresh alert ids to allow a new notification.
- **Notification lifetime.** The once-per-id promise uses Task 8's in-memory
  256-pair history; eviction or app restart permits notification again. Keep
  the history across link flaps. This bounds memory but can re-notify an old id
  after sufficient distinct alerts.
- **Recount command example.** The plan sends `value: 12` with `vote.recount`
  despite giving that action no input. The example here omits `value`, as the
  action rules require; the numeric example uses `rule.set_expected` instead.
- **Examples outside the six fixture types.** The fixture set contains labels
  and state messages only. Action commands/replies and worker-link envelopes
  below are illustrative messages referencing ids and values in those fixtures;
  they are not additional fixture files.

## Model notices

A model whose numbers mean something different from the model it replaces says so with a banner that every one of its
records carries, with `notify: true` and an id that names the model version and the change. The id is the same on every
frame, feed session and case, so each tablet notifies once per feed (the rule of (b) above) and then only shows the
banner; a later change of meaning uses a new id. No new key or message is involved, so a client that draws version 1
displays needs no update. The first one is `needlebox-v135-visible-count` (`info`): "Needlebox v1.35 counts the needles
visible in this frame. Hidden cells are not counted and no count is carried over." What that model reports is in
`docs/engines.md`, "Needle models".

## Rendering defaults and compatibility

A display is present only for an object with integer `v: 1`. With it, none of the
headline, shapes, rows, layers or action wording is derived from legacy stacks.
An absent display clears the previous feed display and restores legacy drawing.
Absent `state.display` clears the previous global display. Disconnect clears both.
Missing or empty `portal.workers` hides the worker picker. No automatic failover
is implied by a worker list; a chosen but disconnected worker is `lost`.

States use the existing tablet palette: `ok` teal (`#3fb6a8`), `settling` and
`check` amber (`#e0a84a`), `held` and `alert` red (`#e5736a`), and `unknown` grey
(`#9a9da3`). A check remains visibly a check through its
state and server note; a held outline can be dashed. Counts are display strings,
including the U+2013 en dash `–` for an unknown value; they are never inferred as 1.
An alert banner remains until omitted by the server. Notification deduplication
uses `(feed_id, banner id)` or `('global', banner id)` across repeated messages
and link flaps; an absent banner does not reset that identity. As specified in
Task 8, the tablet retains 256 identities; eviction after 256 newer pairs or an
app restart permits notification again. This is a bounded in-memory history,
not a lifetime or persistent delivery guarantee.

## Examples from the frozen fixtures

### Record display: final read, check and unknown

From `tv_final.labels.json`:

```json
{
  "v": 1,
  "headline": {
    "label": "Tray total",
    "value": "–",
    "state": "unknown"
  },
  "shapes": [
    {
      "kind": "polygon",
      "pts": [
        [
          150,
          350
        ],
        [
          400,
          350
        ],
        [
          400,
          650
        ],
        [
          150,
          650
        ]
      ],
      "color": "ok",
      "label": "4",
      "label_state": "ok",
      "layer": "counted"
    },
    {
      "kind": "polygon",
      "pts": [
        [
          550,
          350
        ],
        [
          800,
          350
        ],
        [
          800,
          650
        ],
        [
          550,
          650
        ]
      ],
      "color": "ok",
      "label": "8",
      "label_state": "ok",
      "layer": "counted"
    },
    {
      "kind": "polygon",
      "pts": [
        [
          950,
          350
        ],
        [
          1200,
          350
        ],
        [
          1200,
          650
        ],
        [
          950,
          650
        ]
      ],
      "color": "check",
      "label": "9",
      "label_state": "check",
      "layer": "counted"
    },
    {
      "kind": "polygon",
      "pts": [
        [
          1350,
          350
        ],
        [
          1600,
          350
        ],
        [
          1600,
          650
        ],
        [
          1350,
          650
        ]
      ],
      "color": "unknown",
      "label": "–",
      "label_state": "unknown",
      "layer": "counted"
    }
  ],
  "rows": [
    {
      "id": "t1",
      "title": "Forceps stack",
      "value": "4",
      "state": "ok",
      "details": [
        {
          "label": "Reads",
          "text": "4, 4, 4"
        }
      ]
    },
    {
      "id": "t2",
      "title": "Forceps stack",
      "value": "8",
      "state": "ok",
      "details": [
        {
          "label": "Reads",
          "text": "8, 8, 8"
        }
      ]
    },
    {
      "id": "t3",
      "title": "Forceps stack",
      "value": "9",
      "state": "check",
      "note": "Check: reads 9, 10, 9",
      "details": [
        {
          "label": "Reads",
          "text": "9, 10, 9"
        }
      ]
    },
    {
      "id": "t4",
      "title": "Forceps stack",
      "value": "–",
      "state": "unknown",
      "note": "Could not be read",
      "details": [
        {
          "label": "Missing reads",
          "text": "3"
        }
      ]
    }
  ],
  "layers": [
    {
      "id": "counted",
      "title": "Counted",
      "on": true,
      "note": "Counts for each island"
    }
  ],
  "actions": [
    {
      "id": "vote.recount",
      "label": "Count again"
    }
  ]
}
```

### Record display: provisional read

From `tv_provisional.labels.json`:

```json
{
  "v": 1,
  "headline": {
    "label": "Tray total",
    "value": "12",
    "state": "settling",
    "note": "Read 1 of 3"
  },
  "shapes": [
    {
      "kind": "polygon",
      "pts": [
        [
          150,
          350
        ],
        [
          400,
          350
        ],
        [
          400,
          650
        ],
        [
          150,
          650
        ]
      ],
      "color": "settling",
      "label": "4",
      "label_state": "settling",
      "layer": "counted"
    },
    {
      "kind": "polygon",
      "pts": [
        [
          550,
          350
        ],
        [
          800,
          350
        ],
        [
          800,
          650
        ],
        [
          550,
          650
        ]
      ],
      "color": "settling",
      "label": "8",
      "label_state": "settling",
      "layer": "counted"
    }
  ],
  "rows": [
    {
      "id": "t1",
      "title": "Forceps stack",
      "value": "4",
      "state": "settling",
      "note": "Settling",
      "details": [
        {
          "label": "Reads",
          "text": "4"
        }
      ]
    },
    {
      "id": "t2",
      "title": "Forceps stack",
      "value": "8",
      "state": "settling",
      "note": "Settling",
      "details": [
        {
          "label": "Reads",
          "text": "8"
        }
      ]
    }
  ],
  "layers": [
    {
      "id": "counted",
      "title": "Counted",
      "on": true,
      "note": "Counts for each island"
    }
  ],
  "actions": [
    {
      "id": "vote.recount",
      "label": "Count again"
    }
  ]
}
```

### Record display: held count and alerts

From `needle.labels.json`:

```json
{
  "v": 1,
  "headline": {
    "label": "Needles",
    "value": "34",
    "state": "held",
    "note": "Held: box not seen, last count shown"
  },
  "shapes": [
    {
      "kind": "box",
      "pts": [
        [
          600,
          300
        ],
        [
          1300,
          800
        ]
      ],
      "color": "held",
      "dash": true,
      "label": "34",
      "label_state": "held",
      "layer": "box"
    },
    {
      "kind": "point",
      "pts": [
        [
          700,
          500
        ]
      ],
      "color": "ok",
      "layer": "cells"
    },
    {
      "kind": "point",
      "pts": [
        [
          900,
          500
        ]
      ],
      "color": "alert",
      "label": "7",
      "layer": "flags"
    },
    {
      "kind": "point",
      "pts": [
        [
          1100,
          500
        ]
      ],
      "color": "check",
      "label": "12",
      "layer": "flags"
    }
  ],
  "rows": [
    {
      "id": "needles",
      "title": "Needles",
      "value": "34",
      "state": "held",
      "note": "Held: box not seen, last count shown"
    },
    {
      "id": "removed",
      "title": "Removed",
      "value": "1",
      "state": "alert"
    },
    {
      "id": "check",
      "title": "To check",
      "value": "1",
      "state": "check"
    }
  ],
  "banners": [
    {
      "id": "fixture-case-1-removed-7",
      "level": "alert",
      "text": "Needle removed from cell 7",
      "notify": true
    },
    {
      "id": "fixture-case-1-check-12",
      "level": "warn",
      "text": "Detector and cross-check disagree on 1 cell"
    }
  ],
  "layers": [
    {
      "id": "box",
      "title": "Box outline",
      "on": true
    },
    {
      "id": "cells",
      "title": "Counted needles",
      "on": true
    },
    {
      "id": "flags",
      "title": "Removed and to check",
      "on": true
    }
  ],
  "actions": [
    {
      "id": "case.new",
      "label": "New box",
      "confirm": "Start a new box and clear the previous count?"
    }
  ]
}
```

### Record without a display

From `legacy.labels.json`:

```json
{
  "t": "labels",
  "feed_id": "ptz5x",
  "stream_id": "ptz5x",
  "session_id": "11111111-2222-4333-8444-555555555555",
  "config_epoch": 0,
  "seq": 4,
  "capture_monotonic_us": 4000000,
  "v": 1,
  "frame": {
    "width": 1920,
    "height": 1080
  },
  "uid": 4,
  "counter": true,
  "mask_model": "seg7_432",
  "counter_heads": "fixture",
  "n_inst": 1,
  "classes": {
    "forceps_stack": 1
  },
  "t_ms": {
    "total": 20
  },
  "instances": [
    {
      "track": 1,
      "class_id": 0,
      "name": "forceps_stack",
      "score": 0.98,
      "xyxy": [
        600,
        300,
        1000,
        700
      ],
      "polys": [
        [
          [
            600,
            300
          ],
          [
            1000,
            300
          ],
          [
            1000,
            700
          ],
          [
            600,
            700
          ]
        ]
      ]
    }
  ],
  "stacks": [
    {
      "track": 1,
      "shown": 8,
      "name": "forceps_stack",
      "polys": [
        [
          [
            600,
            300
          ],
          [
            1000,
            300
          ],
          [
            1000,
            700
          ],
          [
            600,
            700
          ]
        ]
      ],
      "roi": [
        600,
        300,
        1000,
        700
      ],
      "skipped": false,
      "occluded": false
    }
  ]
}
```

### Feed-independent display and all input kinds

From `global.state.json`:

```json
{
  "t": "state",
  "display": {
    "v": 1,
    "headline": {
      "label": "Expected needles",
      "value": "40",
      "state": "alert",
      "note": "Check all cameras before closing"
    },
    "banners": [
      {
        "id": "rule-1",
        "level": "alert",
        "text": "Needle total does not match the expected count",
        "notify": true
      }
    ],
    "actions": [
      {
        "id": "rule.set_expected",
        "label": "Set expected",
        "input": {
          "kind": "number",
          "label": "Expected needle count",
          "min": 0,
          "max": 200,
          "integer": true,
          "value": 40
        }
      },
      {
        "id": "rule.note",
        "label": "Add note",
        "input": {
          "kind": "text",
          "label": "Short note",
          "max_len": 80
        }
      },
      {
        "id": "rule.mode",
        "label": "Mode",
        "enabled": false,
        "input": {
          "kind": "choice",
          "label": "Counting mode",
          "choices": [
            {
              "value": "count",
              "label": "Count"
            },
            {
              "value": "review",
              "label": "Review"
            }
          ]
        }
      }
    ]
  }
}
```

### Worker list

From `workers.state.json`:

```json
{
  "t": "state",
  "portal": {
    "workers": [
      {
        "id": "thor-box",
        "label": "Thor box",
        "state": "active",
        "note": "TrayVision and needle counter"
      },
      {
        "id": "h100",
        "label": "H100",
        "state": "idle",
        "note": "Stack counter, campaigns and SAM 3.1"
      }
    ]
  }
}
```

### Viewer action command and reply

These use the ids and default input value in `global.state.json`:

```json
{"t":"cmd","id":42,"op":"action","args":{"id":"rule.set_expected","feed":null,"value":40}}
{"t":"reply","id":42,"ok":true,"message":"Expected count updated"}
{"t":"cmd","id":43,"op":"action","args":{"id":"case.new","feed":"ptz5x"}}
{"t":"reply","id":43,"ok":false,"error":"the worker did not answer"}
```

### Worker-link envelopes

`caps: ["display"]` is an additional field of both existing `hello` and
`welcome` messages, not a replacement for their identity/authentication fields.
Only send the new envelopes when the peer has advertised that capability:

```json
{"type":"action","id":"aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee","feed_id":null,"action":"rule.set_expected","value":40}
{"type":"action_reply","id":"aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee","ok":true,"message":"Expected count updated"}
{"type":"display","display":{"v":1,"headline":{"label":"Expected needles","value":"40","state":"alert","note":"Check all cameras before closing"}}}
{"type":"display","display":null}
```

The last message clears the global display. The camera-side relay omits
`state.display` when cleared. It relays only the active worker's global display.

## Circle mode: PTZ on the 20x camera

The operator circles a region on the tablet. The 20x camera (feed `ptz20x`) centres on it and zooms in slowly until it fills the frame. **Back** sends it to its home preset, the full-tray view (preset 1 on the camera; we never write a preset). The 5x camera is never moved: every other feed is refused. The cloud portal answers these commands itself; nothing is forwarded raw.

**(a) Tablet to server**, on the viewer link (any feed may be the selected one; `args.feed` names the camera):

```json
{"t":"cmd","id":50,"op":"ptz","args":{"feed":"ptz20x","do":"circle","box":[0.54,0.14,0.76,0.36],"duration_s":8,"seq":1234}}
{"t":"cmd","id":51,"op":"ptz","args":{"feed":"ptz20x","do":"back"}}
{"t":"cmd","id":52,"op":"ptz","args":{"feed":"ptz20x","do":"stop"}}
{"t":"reply","id":50,"ok":true,"message":"Zooming in"}
{"t":"reply","id":50,"ok":false,"error":"could not find that region in the video; circle it again"}
```

| Key | Value |
|---|---|
| `box` | `[x0, y0, x1, y1]` normalized to the source frame, inside [0, 1], `x1 > x0`, `y1 > y0`, at least 0.03 wide. The tablet fits it to the frame aspect; a box that is not is zoomed to fit whole. |
| `duration_s` | 4, 8 or 15 offered (`ptz.durations`); 3 to 30 accepted. How long the zoom takes. If the camera cannot zoom that fast the zoom takes longer. |
| `seq` | the server frame number (the `seq` of the video frame) shown when the pen went down; the server looks the box up in that frame and tracks it to the newest. Optional: without it the newest frame is used. |

`circle` starts a move (a new circle replaces a running one; at most one a second). `stop` ends the move where it is. `back` goes home at any time. The reply is the usual command reply: `ok` with a short `message`, or `error` (not enabled, locked, no video, region not found, too small, rate limit, camera refused). The reply comes within 3 s; the move itself runs afterwards and is followed in the state below.

**(b) Server to tablet**: a top-level `ptz` object of the `t:"state"` message, keyed by feed. Feeds without PTZ are absent; when PTZ is not configured anywhere the whole key is absent.

```json
{"ptz":{"ptz20x":{"enabled":true,"state":"zoomed","back_saved":true,"durations":[4,8,15],"msg":"Back to full tray in 62 s","home_preset":1,"return_in_s":62}}}
```

| Key | Value |
|---|---|
| `enabled` | the controls work now. False with a reason in `msg` when the camera link is down, the feed is not forwarded, or the kill switch (`ptz.lock` on the camera box) is on. |
| `state` | `idle` (home), `moving` (centring and zooming), `settling` (zoom plan done, fine adjustment), `zoomed` (stopped, away from home), `returning` (on its way home), `error` (stopped where it is; `msg` says why, for example "lost the region"). |
| `back_saved` | always true while a home preset is configured (the tablet's Back chip logic keeps working). |
| `durations` | the zoom times to offer. |
| `msg` | a short line for the user. While `zoomed`: "Back to full tray in N s". |
| `home_preset` | the camera preset Back and the auto return go to. |
| `return_in_s` | only while `zoomed`: whole seconds until the camera goes home by itself. |

**Auto return.** After a move ends the camera is sent home by the Thor after `hold_s` seconds (90 by default, under the camera's own 120 s idle return), unless the operator moves it again (the timer restarts at the next stop) or presses Back. The camera reports no position, so this timer firing first is what keeps the counts-paused state correct. While the kill switch is on, the return waits.

**Counts while the camera is away.** From the first move until the camera is home and has settled: the feed's state reports `power: {"state":"paused","reason":"camera moving"}` (the tablet's existing paused banner and greyed counts), empty labels are published at once, results are dropped and no inference runs. When home is reached (plus 5 s for the move to finish) the engines are reset and results from the first 1.5 s after that (autofocus) are dropped too, then counts resume. `error` states keep counts paused while the camera is away.

**(c) Worker link, H100 to Thor** (not seen by tablets): `{"type":"command","id":"..","op":"ptz","feed_id":"ptz20x","args":{"do":"velocity|stop|back","pan":p,"tilt":t,"zoom":z,"ttl_ms":500}}`. `velocity` takes `pan`, `tilt`, `zoom` in [-1, 1] and `ttl_ms` 1..1000 (ONVIF signs: +pan right, +tilt up, +zoom in); `stop` and `back` take nothing else; unknown keys, other feeds and out-of-range values are rejected. The reply is the usual command `reply`. The Thor's `portal` state carries per feed `ptz: {enabled, away, moving, locked, error, mode, home_preset, hold_s, return_in_s?, home_age_s?}`, which the servo follows.
