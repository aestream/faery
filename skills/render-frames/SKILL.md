---
name: render-frames
description: >-
  Load when the user wants to render videos, GIFs, or fixed-rate frame
  sequences from event recordings (e.g. "render 13 ms frames from this
  recording", "make a video of my .es file", "render with a colorblind-friendly
  colormap"), or when frames look wrong, come out at irregular intervals, or
  video output fails. Quickstart: `examples/render_13ms_frames.py`. Covers
  regularize -> render -> to_file/to_files, decay and tau choices, colormap
  selection, and colorblindness simulation.
license: LGPL-3.0-only
metadata: {display-name: "Render frames and videos", faery-version: "0.7.1"}
---

# Render frames and videos — fixed-rate frames from event recordings

## Quickstart (pip install faery numpy is enough)

    python skills/render-frames/examples/render_13ms_frames.py   # from the repo root
    python examples/render_13ms_frames.py                        # from this skill's directory (e.g. after `npx skills add`)

Expected (deterministic), verbatim:

    recording: dvs.es (320x240, 00:00:00.000000 -> 00:00:00.999001)
    input stream: FiniteEventsStream
    regularize(76.92 Hz) -> FiniteRegularEventsStream (13000 us packets)
    render(batlow, exponential, tau=13 ms) -> FiniteRegularFrameStream
    first frame: t=00:00:00.013000 shape=(240, 320, 4) dtype=uint8
    wrote frame_0.png next to this script
    frames: 77
    colorblind check: batlow under deuteranopia simulation has 256 samples (sequential)

plus `frame_0.png` next to the script. A non-empty plot = your setup works.

<!-- expect: recording: dvs.es (320x240, 00:00:00.000000 -> 00:00:00.999001) -->
<!-- expect: regularize(76.92 Hz) -> FiniteRegularEventsStream (13000 us packets) -->
<!-- expect: render(batlow, exponential, tau=13 ms) -> FiniteRegularFrameStream -->
<!-- expect: first frame: t=00:00:00.013000 shape=(240, 320, 4) dtype=uint8 -->
<!-- expect: wrote frame_0.png next to this script -->
<!-- expect: frames: 77 -->
<!-- expect: colorblind check: batlow under deuteranopia simulation has 256 samples (sequential) -->

## Cheat sheet — defaults that work

| knob | start with | note |
|---|---|---|
| frame duration | whatever the task needs | frequency_hz = 1 / duration; 13 ms -> 76.92 Hz |
| decay | `"exponential"` | `"linear"` and `"window"` also generate values in [0, 1] directly |
| tau | the frame duration | longer tau = longer motion trails; `13 * faery.ms` or `"00:00:00.013000"` |
| colormap | `faery.colormaps.batlow` | perceptually uniform, colorblind-safe (Crameri colormaps) |
| video output | `frames.to_file("out.mp4", frame_rate=...)` | frame_rate is playback speed, independent of packet rate |
| image sequence | `frames.to_files("frames/frame_{index}.png")` | one image per packet |
| colorblind check | `colormap.colorblindness_simulation("deuteranopia")` | also `"protanopia"`, `"tritanopia"` |

`faery.ms`, `faery.s`, `faery.us` are `Time` constants: `13 * faery.ms` is a
duration, `frame.t.to_timecode()` formats a timestamp as `hh:mm:ss.µµµµµµ`.

## Type guardrails — what the pipeline may do next

The stream type decides which operations exist. Methods that don't apply to
the current stream type simply don't exist on it — you get an `AttributeError`
immediately, not a wrong result mid-stream. The transitions below are
machine-checked against the declared return types in `python/faery/events_stream.py`:

<!-- guardrail: FiniteEventsStream.regularize -> FiniteRegularEventsStream -->
<!-- guardrail: EventsStream.regularize -> RegularEventsStream -->
<!-- guardrail: FiniteRegularEventsStream.render -> FiniteRegularFrameStream -->
<!-- guardrail: FiniteEventsStream.to_array -> numpy.ndarray -->

- A file input is a `FiniteEventsStream`: finite, irregular packets.
- `regularize(frequency_hz=...)` makes packets fixed-duration. On a finite
  stream it returns a `FiniteRegularEventsStream`; on an infinite stream
  (camera, UDP) a `RegularEventsStream`.
- `render(...)` converts events to frames and preserves finiteness and
  regularity: finite regular in, finite regular frame stream out.
- `to_array()` exists only on finite streams. Video `to_file()` needs a
  finite *regular* frame stream.
- The four stream classes are **siblings, not subclasses**: a finite stream is
  not an instance of `EventsStream`. When classifying at runtime, test from
  the most specific class (`FiniteRegularEventsStream`) to the least
  (`EventsStream`), as the quickstart example does.
- `render` without `regularize` does not fail — it renders one frame per
  *packet*, so frames arrive at irregular intervals. Always regularize first
  when you need fixed-rate frames.

## "It doesn't work" checklist

- **Frames arrive at irregular intervals** -> you skipped `regularize`; render
  emits one frame per input packet, and file packets have arbitrary durations.
- **`AttributeError: to_file` / `to_array`** -> the stream is infinite (camera,
  UDP). Slice it first with `time_slice(start, end)` or `event_slice(start, end)`
  to make it finite.
- **Video has wrong speed** -> `to_file(frame_rate=...)` is playback frame
  rate, not the packet rate; match it to your `regularize` frequency.
- **Frames look washed out or too dark** -> adjust `tau` (trail length) or use
  `decay="cumulative"` with `minimum_clip`/`maximum_clip` tone-mapping.
- **Colors are hard to distinguish for colorblind viewers** -> pick a
  perceptually uniform colormap (`batlow`, `devon`, ...) and verify with
  `colorblindness_simulation`; avoid rainbow-style maps.
- **First frame is empty** -> normal: the first packet covers
  `[start, start + 1/frequency)` and may contain few events.

## Concepts in five bullets

- Event recordings are streams of packets with arbitrary durations; rendering
  to fixed-rate frames requires `regularize` first.
- Stream types encode finiteness (known end?) and regularity (fixed packet
  duration?); operations are only available on the types that support them.
- `render` maps events to RGBA frames via a decay function (how fast activity
  fades) and a colormap (how values map to colors).
- Finiteness and regularity are preserved by `render`; `regularize` adds
  regularity; slicing adds finiteness.
- Output frame rate (playback) and packet rate (data) are independent knobs.

## Sources (read for depth)

- `docs/concepts.md` — stream types and transformations — online: https://aestream.github.io/faery/concepts/
- `docs/quickstart.md` — first pipelines — online: https://aestream.github.io/faery/quickstart/
- `docs/python.md` — Python API overview — online: https://aestream.github.io/faery/python/
- The Faery paper, *Faery: a lazy algebra for event streams with bounded
  memory* — the typed algebra behind the guardrails above — online: https://github.com/aestream/faery
