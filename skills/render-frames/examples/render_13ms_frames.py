"""Render fixed-rate 13 ms frames from an event recording with a colorblind-friendly colormap.

Run from the repository root:

    python skills/render-frames/examples/render_13ms_frames.py

or from this skill's directory (e.g. after `npx skills add` copied it out of
the repository):

    python examples/render_13ms_frames.py

Requires: pip install faery numpy
"""

import pathlib
import urllib.request

import faery

FRAME_DURATION = 13 * faery.ms
FREQUENCY_HZ = 1.0 / FRAME_DURATION.to_seconds()

# The recording ships with the faery repository; download it if this skill was
# copied out of the repository (e.g. by `npx skills add`).
PATH = pathlib.Path(__file__).parents[3] / "tests" / "data" / "dvs.es"
if not PATH.exists():
    PATH = pathlib.Path(__file__).parent / "dvs.es"
    if not PATH.exists():
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/aestream/faery/main/tests/data/dvs.es",
            PATH,
        )


def stream_type(stream) -> str:
    """Classify a stream by the documented stream types.

    The four classes are siblings, not subclasses: a finite stream is NOT an
    instance of EventsStream. Test from the most specific to the least
    specific class.
    """
    for cls in (
        faery.FiniteRegularEventsStream,
        faery.FiniteEventsStream,
        faery.RegularEventsStream,
        faery.EventsStream,
        faery.FiniteRegularFrameStream,
        faery.FiniteFrameStream,
        faery.RegularFrameStream,
        faery.FrameStream,
    ):
        if isinstance(stream, cls):
            return cls.__name__
    return type(stream).__name__


stream = faery.events_stream_from_file(PATH)
start, end = stream.time_range()
width, height = stream.dimensions()
print(
    f"recording: {PATH.name} ({width}x{height}, {start.to_timecode()} -> {end.to_timecode()})"
)
print(f"input stream: {stream_type(stream)}")

regular = stream.regularize(frequency_hz=FREQUENCY_HZ)
print(
    f"regularize({FREQUENCY_HZ:.2f} Hz) -> {stream_type(regular)} "
    f"({FRAME_DURATION.to_microseconds()} us packets)"
)

frames = regular.render(
    decay="exponential", tau=FRAME_DURATION, colormap=faery.colormaps.batlow
)
print(f"render(batlow, exponential, tau=13 ms) -> {stream_type(frames)}")

count = 0
for frame in frames:
    if count == 0:
        print(
            f"first frame: t={frame.t.to_timecode()} "
            f"shape={frame.pixels.shape} dtype={frame.pixels.dtype}"
        )
        frame.to_file(pathlib.Path(__file__).parent / "frame_0.png")
        print("wrote frame_0.png next to this script")
    count += 1
print(f"frames: {count}")

simulated = faery.colormaps.batlow.colorblindness_simulation("deuteranopia")
print(
    f"colorblind check: batlow under deuteranopia simulation "
    f"has {len(simulated.rgba)} samples ({simulated.type})"
)
