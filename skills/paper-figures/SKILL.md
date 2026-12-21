---
name: paper-figures
description: >-
  Load when the user wants to make figures or plots from event recordings
  (e.g. "plot the event rate over time", "make a kinectograph for my paper",
  "generate an event-rate curve as SVG", "visualize when activity peaks"),
  or when a figure looks wrong or empty. Quickstart:
  `examples/event_rate_figure.py`. Covers to_event_rate, EventRate.to_file,
  and figure-oriented outputs.
license: LGPL-3.0-only
metadata: {display-name: "Paper figures", faery-version: "0.7.1"}
---

# Paper figures — plots and visualizations from recordings

## Quickstart (pip install faery numpy is enough)

    python skills/paper-figures/examples/event_rate_figure.py   # from the repo root
    python examples/event_rate_figure.py                        # from this skill's directory

Expected (deterministic), verbatim:

    recording: dvs.es, 00:00:00.000000 -> 00:00:00.999001
    event rate: 100 samples, peak 7961762 events/s
    wrote event_rate.svg (8017 bytes)

<!-- expect: recording: dvs.es, 00:00:00.000000 -> 00:00:00.999001 -->
<!-- expect: event rate: 100 samples, peak 7961762 events/s -->
<!-- expect: wrote event_rate.svg (8017 bytes) -->

## Cheat sheet — defaults that work

| figure | how |
|---|---|
| event-rate curve | `stream.to_event_rate(samples=100)` then `rate.to_file("rate.svg")` |
| sample count | more `samples` = finer time resolution; 100-1600 typical |
| kinectograph | `stream.to_kinectograph()` on a finite regular stream |
| color theme | `rate.to_file(path, color_theme=faery.DARK_COLOR_THEME)` for dark slides |
| log scale | event-rate figures default to log y-scale; pass `y_log_scale=False` for linear |

## Type guardrails — what the pipeline may do next

<!-- guardrail: FiniteEventsStream.to_event_rate -> EventRate -->

- `to_event_rate` needs a finite stream (it bins over the known time range);
  slice live sources first.
- Figure objects (`EventRate`, `Kinectograph`) are terminal outputs: they
  render to SVG/files, they are not streams themselves.
- The number of samples is a resolution choice, not a data change: the same
  recording gives the same curve shape at any sample count.

## "It doesn't work" checklist

- **AttributeError on `to_event_rate`** -> the stream is infinite; slice it
  first (see `pipeline-troubleshooting`).
- **Figure is empty or flat** -> check the time range covers the activity;
  the recording may be mostly silent in the sliced window.
- **Peak looks wrong** -> event rate depends on bin count; compare across
  `samples` values before concluding.
- **SVG won't open** -> check the file extension determines the format;
  `.svg` renders vector output.

## Concepts in five bullets

- Event-rate curves bin events over time and plot counts (or rates) per bin —
  the canonical "when did activity happen" figure.
- Figure generation is a terminal operation on finite streams, not a filter.
- Sample count trades temporal resolution against noise in the curve.
- Faery renders figures directly to SVG for direct inclusion in papers.
- Color themes keep figures consistent with light or dark documents.

## Sources (read for depth)

- `docs/python.md` — Python API overview — online: https://aestream.github.io/faery/python/
- `docs/concepts.md` — stream types — online: https://aestream.github.io/faery/concepts/
