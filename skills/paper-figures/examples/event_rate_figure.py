"""Plot the event rate of a recording as an SVG figure.

Run from the repository root:

    python skills/paper-figures/examples/event_rate_figure.py

or from this skill's directory (e.g. after `npx skills add`):

    python examples/event_rate_figure.py

Requires: pip install faery numpy
"""

import pathlib
import tempfile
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

stream = faery.events_stream_from_file(PATH)
start, end = stream.time_range()
print(f"recording: {PATH.name}, {start.to_timecode()} -> {end.to_timecode()}")

# to_event_rate bins the stream into `samples` time bins and produces an
# EventRate figure object; to_file renders it as an SVG.
rate = stream.to_event_rate(samples=100)
print(f"event rate: {len(rate.samples)} samples, peak {rate.samples.max():.0f} events/s")

with tempfile.TemporaryDirectory() as directory:
    svg_path = pathlib.Path(directory) / "event_rate.svg"
    rate.to_file(svg_path)
    print(f"wrote {svg_path.name} ({svg_path.stat().st_size} bytes)")
