---
name: clean-recording
description: >-
  Load when the user wants to clean an event recording before analysis
  (e.g. "my recording has hot pixels", "remove noisy pixels", "there are
  saturation-line artifacts from the arbiter", "filter noise before feeding
  my model"), or when filtered results depend on chunk size. Quickstart:
  `examples/remove_hot_pixels.py`. Covers filter_hot_pixels,
  filter_arbiter_saturation_lines, and the packet-wise caveat.
license: LGPL-3.0-only
metadata: {display-name: "Clean recordings", faery-version: "0.7.1"}
---

# Clean recordings — remove hot pixels and artifacts before analysis

## Quickstart (pip install faery numpy is enough)

    python skills/clean-recording/examples/remove_hot_pixels.py   # from the repo root
    python examples/remove_hot_pixels.py                          # from this skill's directory (e.g. after `npx skills add`)

Expected (deterministic), verbatim:

    synthetic: kept 200/1200 events, hot pixel kept 0/1000
    dvs.es: kept 472919/473225 events, removed 306

<!-- expect: synthetic: kept 200/1200 events, hot pixel kept 0/1000 -->
<!-- expect: dvs.es: kept 472919/473225 events, removed 306 -->

## Cheat sheet — defaults that work

| knob | start with | note |
|---|---|---|
| packet rate | `regularize(frequency_hz=60.0)` first | the filter counts per packet; results depend on packet boundaries |
| `maximum_relative_event_count` | `3.0` | a pixel is kept if its count < threshold x its most active neighbor's count; must exceed 2 to keep isolated single events |
| saturation lines | `filter_arbiter_saturation_lines(maximum_line_fill_ratio=...)` | removes rows/columns filled by arbiter artifacts |
| polarity noise | `remove_off_events()` / `remove_on_events()` | drop one polarity entirely |

**Threshold semantics**: counts include a +1 baseline (empty pixels count 1),
so an isolated single-event pixel has count 2. Thresholds <= 2 remove normal
isolated activity along with the hot pixels; start at 3.0 and tune upward.

## Type guardrails — what the pipeline may do next

<!-- guardrail: FiniteEventsStream.regularize -> FiniteRegularEventsStream -->
<!-- guardrail: FiniteEventsStream.filter_hot_pixels -> FiniteEventsStream -->
<!-- guardrail: FiniteRegularEventsStream.filter_hot_pixels -> FiniteRegularEventsStream -->

- `filter_hot_pixels` preserves the stream type: finite in, finite out;
  regular in, regular out.
- **Packet-wise caveat**: the filter counts events per pixel *within each
  packet*, so its output depends on where packets are cut. Regularize first
  with a deliberate frequency, and keep that frequency fixed when comparing
  results across runs. This operation sits outside the packet-independent
  core of the algebra (see the Faery paper).
- Cleaning early reduces data volume for everything downstream.

## "It doesn't work" checklist

- **Everything got removed** -> threshold too low (<= 2 removes isolated
  single events); start at 3.0.
- **Hot pixels survive** -> threshold too high, or the hot pixel's neighbors
  are also active; lower the threshold or clean per-packet with a finer
  packet rate.
- **Results differ between runs / chunk sizes** -> packet-wise filter;
  fix the `regularize` frequency.
- **Artifacts remain after filtering** -> try
  `filter_arbiter_saturation_lines` for row/column artifacts, or crop to the
  region of interest.

## Concepts in five bullets

- Hot pixels are pixels that fire far more than their neighbors; the filter
  compares each pixel's per-packet count to its neighbors'.
- Cleaning is a stream-to-stream filter: type-preserving and chainable.
- Packet-wise operations trade packet-independence for locality; fix the
  packet rate to make results reproducible.
- Filtering early reduces memory and compute downstream.
- Always verify cleaning on a small slice before applying it to a dataset.

## Sources (read for depth)

- `docs/concepts.md` — stream types and filters — online: https://aestream.github.io/faery/concepts/
- `docs/python.md` — Python API overview — online: https://aestream.github.io/faery/python/
- The Faery paper, *Faery: a lazy algebra for event streams with bounded
  memory* — packet independence and which operations sit outside it —
  online: https://github.com/aestream/faery
