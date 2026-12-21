"""Remove hot pixels from a recording before analysis.

Run from the repository root:

    python skills/clean-recording/examples/remove_hot_pixels.py

or from this skill's directory (e.g. after `npx skills add`):

    python examples/remove_hot_pixels.py

Requires: pip install faery numpy
"""

import pathlib
import urllib.request

import numpy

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

# Part 1: a synthetic recording with one hot pixel, so the effect is unambiguous.
# Pixel (5, 5) fires 1000 times; 200 normal events land on other pixels.
DIMENSIONS = (32, 24)
events = numpy.zeros(1200, dtype=faery.EVENTS_DTYPE)
events["t"] = numpy.arange(1200, dtype=numpy.uint64) * 1000
events["x"] = 5
events["y"] = 5
events["on"] = True
events[1000:]["x"] = 10 + numpy.arange(200, dtype=numpy.uint16) % 16
events[1000:]["y"] = 10 + numpy.arange(200, dtype=numpy.uint16) % 8

# filter_hot_pixels counts events per pixel within each packet, so regularize
# first with a deliberate packet rate: the result depends on packet boundaries.
regular = faery.events_stream_from_array(events, DIMENSIONS).regularize(frequency_hz=100.0)
kept = numpy.concatenate(list(regular.filter_hot_pixels(maximum_relative_event_count=3.0)))
hot_kept = int(((kept["x"] == 5) & (kept["y"] == 5)).sum())
print(f"synthetic: kept {len(kept)}/1200 events, hot pixel kept {hot_kept}/1000")

# Part 2: the same filter on a real recording.
total = len(faery.events_stream_from_file(PATH).to_array())
regular = faery.events_stream_from_file(PATH).regularize(frequency_hz=60.0)
kept_total = sum(
    len(packet) for packet in regular.filter_hot_pixels(maximum_relative_event_count=3.0)
)
print(f"dvs.es: kept {kept_total}/{total} events, removed {total - kept_total}")
