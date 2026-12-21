---
name: live-streaming
description: >-
  Load when the user wants to process live event sources (e.g. "stream from
  my camera", "send events over UDP to another machine", "record 10 seconds
  from my camera", "process live data for hours without memory growth"), or
  when a live pipeline hangs, grows memory, or fails on to_array. Quickstart:
  `examples/udp_loopback.py`. Covers infinite streams, slicing, UDP
  input/output, and bounded-memory processing.
license: LGPL-3.0-only
metadata: {display-name: "Live streaming", faery-version: "0.7.1"}
---

# Live streaming — cameras, UDP, and infinite streams

## Quickstart (pip install faery numpy is enough; no camera needed)

    python skills/live-streaming/examples/udp_loopback.py   # from the repo root
    python examples/udp_loopback.py                         # from this skill's directory

Expected (deterministic), verbatim:

    sent 500 events over UDP, received 500
    udp stream to_array exists: False
    after time_slice, to_array exists: True

<!-- expect: sent 500 events over UDP, received 500 -->

## Cheat sheet — defaults that work

| task | how |
|---|---|
| read from UDP | `faery.events_stream_from_udp(dimensions=(w, h), address=("host", port))` — an infinite stream |
| write to UDP | `stream.to_udp(address, format="t64_x16_y16_on8", events_per_packet=...)` |
| bound a live stream | `stream.time_slice(start, end)` or `event_slice(start, end)` -> finite |
| fixed-rate live packets | `regularize(frequency_hz=...)` on the (possibly sliced) stream |
| record N seconds from a camera | `camera.time_slice(0, N * faery.s).to_file("out.es")` |
| long-running processing | iterate packets; never call `to_array` on an infinite stream |

UDP formats: `"t64_x16_y16_on8"` (64-bit timestamps) and `"t32_x16_y15_on1"`
(compact). Match the format on sender and receiver.

## Type guardrails — what the pipeline may do next

<!-- guardrail: EventsStream.time_slice -> FiniteEventsStream -->
<!-- guardrail: EventsStream.regularize -> RegularEventsStream -->

- Camera and UDP inputs are `EventsStream`: infinite and irregular. Nothing
  that needs an end (`to_array`, video `to_file`) exists on them.
- `time_slice` / `event_slice` make a live stream finite — the one-way door
  into collection and file output.
- `regularize` on an infinite stream gives a `RegularEventsStream`: fixed-rate
  packets, still infinite. Slice first if you also need an end.
- Processing packet-by-packet keeps memory bounded no matter how long the
  stream runs (the Faery paper's type-level memory bound).

## "It doesn't work" checklist

- **Receiver gets nothing** -> check address/port and that sender and receiver
  use the same UDP `format`; give the receiver a moment to bind before sending.
- **AttributeError on `to_array` / video `to_file`** -> the stream is
  infinite; slice it first (see `pipeline-troubleshooting`).
- **Memory grows over hours** -> you are collecting packets somewhere; iterate
  instead, and check for lists that accumulate across packets.
- **Packets arrive at irregular times** -> the source is irregular by nature;
  `regularize` if downstream needs fixed rates.
- **Loopback drops packets** -> transient loss happens; retry, or use a file
  input for deterministic tests.

## Concepts in five bullets

- Live sources are infinite streams: they have no known end, so operations
  requiring an end are unavailable until you slice.
- UDP moves packets between processes/machines; the format string must match
  on both ends.
- Slicing converts an infinite stream into a finite one — the key transition
  for recording and collection.
- Packet-by-packet iteration bounds memory independently of stream length.
- Regularization decouples source timing from downstream processing rates.

## Sources (read for depth)

- `docs/inputs/udp.md` — UDP streams — online: https://aestream.github.io/faery/inputs/udp/
- `docs/inputs/cameras.md` — event cameras — online: https://aestream.github.io/faery/inputs/cameras/
- `docs/concepts.md` — stream types and transformations — online: https://aestream.github.io/faery/concepts/
- The Faery paper, *Faery: a lazy algebra for event streams with bounded
  memory* — bounded-memory guarantees for infinite streams — online: https://github.com/aestream/faery
