---
name: pipeline-troubleshooting
description: >-
  Load when a faery pipeline fails or behaves unexpectedly: AttributeError on
  to_array or to_file, frames arriving at irregular intervals, empty or
  wrong-speed videos, isinstance checks giving surprising results, or "my
  pipeline worked on a file but not on my camera". Quickstart:
  `examples/diagnose_common_failures.py`. Covers the stream-type guardrails
  behind the most common failures and their fixes.
license: LGPL-3.0-only
metadata: {display-name: "Pipeline troubleshooting", faery-version: "0.7.1"}
---

# Pipeline troubleshooting — diagnose the common failures

## Quickstart (pip install faery numpy is enough)

    python skills/pipeline-troubleshooting/examples/diagnose_common_failures.py   # from the repo root
    python examples/diagnose_common_failures.py                                    # from this skill's directory

Expected (deterministic), verbatim:

    symptom 1: live stream is EventsStream
      to_array exists: False
      after time_slice: FiniteEventsStream, to_array exists: True
    symptom 2: render without regularize gave 37 frames
      render after regularize(76.92 Hz) gave 77 frames
    symptom 3: isinstance(file_stream, EventsStream): False
      correct classification: FiniteEventsStream

<!-- expect: symptom 1: live stream is EventsStream -->
<!-- expect: symptom 2: render without regularize gave 37 frames -->
<!-- expect:   render after regularize(76.92 Hz) gave 77 frames -->
<!-- expect: symptom 3: isinstance(file_stream, EventsStream): False -->

## Cheat sheet — symptom -> cause -> fix

| symptom | cause | fix |
|---|---|---|
| `AttributeError: to_array` / `to_file` | stream is infinite (camera, UDP) | `time_slice(start, end)` or `event_slice(start, end)` first |
| frames at irregular intervals | `render` without `regularize` emits one frame per packet | `regularize(frequency_hz=...)` before `render` |
| video plays at wrong speed | playback `frame_rate` != packet rate | match `to_file(frame_rate=...)` to the `regularize` frequency |
| `isinstance(s, EventsStream)` is False on a file stream | the four classes are siblings, not subclasses | classify most-specific-first (see below) |
| empty first frame | first packet may contain few events | normal; check later packets |
| results change with chunk size | packet-wise operation (e.g. `filter_hot_pixels`, packet `map`) | regularize with a deliberate frequency first |

## Type guardrails — the rules behind the fixes

<!-- guardrail: EventsStream.time_slice -> FiniteEventsStream -->
<!-- guardrail: EventsStream.regularize -> RegularEventsStream -->
<!-- guardrail: FiniteEventsStream.regularize -> FiniteRegularEventsStream -->

- Finiteness is one-way: slicing makes a stream finite, nothing makes it
  infinite again. Operations that need an end (`to_array`, video `to_file`)
  exist only on finite streams.
- Regularity is reversible: `regularize` adds it, `chunks` removes it.
- The four stream classes per payload are **siblings**: a finite stream is
  not an instance of `EventsStream`. To classify at runtime, test
  `FiniteRegularEventsStream`, then `FiniteEventsStream`, then
  `RegularEventsStream`, then `EventsStream` (and the frame equivalents).
- Some operations fail silently rather than loudly: `render` without
  `regularize` produces irregular frames instead of raising. When output
  looks wrong but no error occurred, check packet rates first.

## "It doesn't work" checklist

- **Worked on a file, fails on the camera** -> the camera stream is infinite;
  every operation that needs an end requires a slice first.
- **No error but wrong output** -> suspect packet-wise operations and missing
  `regularize`; print packet count and durations to confirm.
- **Type checks behave unexpectedly** -> use the most-specific-first
  classification order above, or check method availability with `hasattr`.
- **Still stuck** -> inspect the stream: `type(s).__name__`,
  `s.dimensions()`, `s.time_range()` (finite only), and iterate a few packets
  to see their sizes.

## Concepts in five bullets

- Stream types encode finiteness (known end?) and regularity (fixed packet
  duration?); method availability follows the type.
- Most failures are type errors caught at attribute-access time — read the
  AttributeError as "this operation needs a different stream type".
- Infinite sources (camera, UDP) must be sliced before collecting or
  rendering to file.
- Regularization is required whenever output timing matters.
- Silent wrongness (irregular frames, packet-dependent filters) is more
  dangerous than loud errors; verify timing and counts.

## Sources (read for depth)

- `docs/concepts.md` — stream types and transformations — online: https://aestream.github.io/faery/concepts/
- `docs/quickstart.md` — first pipelines — online: https://aestream.github.io/faery/quickstart/
- The Faery paper, *Faery: a lazy algebra for event streams with bounded
  memory* — the typed algebra behind the guardrails — online: https://github.com/aestream/faery
