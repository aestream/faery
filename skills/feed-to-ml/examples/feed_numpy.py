"""Hand regularized event packets to numpy via the DLPack protocol.

Run from the repository root:

    python skills/feed-to-ml/examples/feed_numpy.py

or from this skill's directory (e.g. after `npx skills add`):

    python examples/feed_numpy.py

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

# regularize produces fixed-duration packets; to_dlpack_frame rasterizes each
# packet into a polarity-split (2, height, width) frame exposed via DLPack.
stream = faery.events_stream_from_file(PATH).regularize(frequency_hz=60.0)
width, height = stream.dimensions()
print(f"stream: {width}x{height} at 60 Hz")

count = 0
for packet in stream.to_dlpack_frame(dtype="u8"):
    frame = numpy.from_dlpack(packet)
    if count == 0:
        print(f"first frame: shape={frame.shape} dtype={frame.dtype} sum={int(frame.sum())}")
    count += 1
print(f"frames handed over: {count}")
