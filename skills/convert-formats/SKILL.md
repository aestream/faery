---
name: convert-formats
description: >-
  Load when the user wants to convert event recordings between formats
  (e.g. "my colleague sent me a .raw file but my tools read AEDAT", "convert
  my .es recording to CSV for MATLAB", "which formats does faery support"),
  or when a conversion loses events or timestamps. Quickstart:
  `examples/convert_es_to_csv.py`. Covers the supported formats, to_file
  outputs, and verifying conversions by reading them back.
license: LGPL-3.0-only
metadata: {display-name: "Convert formats", faery-version: "0.7.1"}
---

# Convert formats — move recordings between event formats

## Quickstart (pip install faery numpy is enough)

    python skills/convert-formats/examples/convert_es_to_csv.py   # from the repo root
    python examples/convert_es_to_csv.py                          # from this skill's directory (e.g. after `npx skills add`)

Expected (deterministic), verbatim:

    input: dvs.es, 473225 events
    wrote converted.csv (7764209 bytes)
    read back: 473225 events
    event count preserved: True
    first timestamp preserved: True
    last timestamp preserved: True

<!-- expect: input: dvs.es, 473225 events -->
<!-- expect: wrote converted.csv (7764209 bytes) -->
<!-- expect: read back: 473225 events -->

## Cheat sheet — defaults that work

| task | how |
|---|---|
| read any supported file | `faery.events_stream_from_file(path)` — type is detected from the extension/header |
| write a format | `stream.to_file("out.<ext>")` — type is guessed from the extension |
| supported inputs | `.es`, `.aedat4`, `.raw` (EVT2/EVT3), `.dat`, `.csv` |
| supported outputs | `.es`, `.aedat4`, `.raw`, `.dat`, `.csv` (plus video/image outputs on frame streams) |
| verify a conversion | read the output back with `events_stream_from_file` and compare event counts and first/last timestamps |
| EVT/DAT without header info | pass `dimensions_fallback=(width, height)` and `version_fallback="evt3"` / `"dat2"` |
| AEDAT with multiple streams | pass `track_id` to select the stream |

## Type guardrails — what the pipeline may do next

<!-- guardrail: FiniteEventsStream.to_array -> numpy.ndarray -->
<!-- guardrail: EventsStream.time_slice -> FiniteEventsStream -->
<!-- guardrail: FiniteEventsStream.time_slice -> FiniteEventsStream -->

- A file input is a `FiniteEventsStream`: `to_array()` and `to_file()` exist
  on it, and `time_slice` keeps it finite.
- Converting never requires regularization: event-to-event conversion works
  directly on the finite stream.
- Always verify a conversion by reading the output back — format quirks
  (timestamp overflow in AEDAT/DAT, CSV separator conventions) are easier to
  catch with a count comparison than by eye.

## "It doesn't work" checklist

- **`to_file` raises about non-monotonic timestamps** -> AEDAT and DAT require
  monotonically increasing timestamps; sort or re-base the stream first
  (e.g. after `reverse`).
- **Converted file has wrong dimensions** -> EVT/DAT headers may not carry the
  sensor size; pass `dimensions_fallback` on read.
- **CSV roundtrip mismatch** -> check the separator/header conventions match
  between writer and reader (`CsvProperties`).
- **AttributeError on `to_array`** -> the stream is infinite (camera/UDP);
  slice it first — see the `pipeline-troubleshooting` skill.

## Concepts in five bullets

- Faery detects input formats from file extension and header; output formats
  from the target extension.
- Event-to-event conversion is a direct stream-to-stream operation; no
  binning into frames is involved.
- Finite streams can be collected (`to_array`) and written (`to_file`);
  infinite streams must be sliced first.
- Some formats impose constraints (monotonic timestamps, header metadata)
  that the encoder enforces loudly.
- Reading a conversion back is the cheapest verification of correctness.

## Sources (read for depth)

- `docs/inputs/files.md` — supported file formats — online: https://aestream.github.io/faery/inputs/files/
- `docs/python.md` — Python API overview — online: https://aestream.github.io/faery/python/
- `docs/cli.md` — command-line conversion — online: https://aestream.github.io/faery/cli/
