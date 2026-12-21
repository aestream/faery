"""Diagnose the three most common pipeline failures and their fixes.

Run from the repository root:

    python skills/pipeline-troubleshooting/examples/diagnose_common_failures.py

or from this skill's directory (e.g. after `npx skills add`):

    python examples/diagnose_common_failures.py

Requires: pip install faery numpy
"""

import pathlib
import urllib.request

import faery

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


# Symptom 1: AttributeError on to_array / to_file for a live (infinite) stream.
# A UDP input is infinite: it has no known end, so collecting it is meaningless.
live = faery.events_stream_from_udp(dimensions=(640, 480), address=("localhost", 29911))
print(f"symptom 1: live stream is {stream_type(live)}")
print(f"  to_array exists: {hasattr(live, 'to_array')}")
finite = live.time_slice(0 * faery.s, 5 * faery.s)
print(f"  after time_slice: {stream_type(finite)}, to_array exists: {hasattr(finite, 'to_array')}")

# Symptom 2: frames arrive at irregular intervals.
# render without regularize emits one frame per input packet; file packets
# have arbitrary durations, so the frame times are irregular.
stream = faery.events_stream_from_file(PATH)
irregular = stream.render(
    decay="exponential", tau=13 * faery.ms, colormap=faery.colormaps.batlow
)
irregular_count = sum(1 for _ in irregular)
regular = stream.regularize(frequency_hz=1.0 / 0.013).render(
    decay="exponential", tau=13 * faery.ms, colormap=faery.colormaps.batlow
)
regular_count = sum(1 for _ in regular)
print(f"symptom 2: render without regularize gave {irregular_count} frames")
print(f"  render after regularize(76.92 Hz) gave {regular_count} frames")

# Symptom 3: isinstance(stream, faery.EventsStream) is False for a file input.
# The four stream classes are siblings, not subclasses; classify from the
# most specific class to the least specific (see stream_type above).
file_stream = faery.events_stream_from_file(PATH)
print(f"symptom 3: isinstance(file_stream, EventsStream): {isinstance(file_stream, faery.EventsStream)}")
print(f"  correct classification: {stream_type(file_stream)}")
