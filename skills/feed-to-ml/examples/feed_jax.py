"""Hand regularized event packets to JAX via DLPack.

Run from the repository root:

    python skills/feed-to-ml/examples/feed_jax.py

or from this skill's directory (e.g. after `npx skills add`):

    python examples/feed_jax.py

Requires: pip install faery numpy jax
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

# to_jax_frames is a convenience wrapper around to_dlpack_frame: each packet
# is rasterized and imported into JAX via DLPack, without an intermediate copy.
stream = faery.events_stream_from_file(PATH).regularize(frequency_hz=60.0)
width, height = stream.dimensions()
print(f"stream: {width}x{height} at 60 Hz")

count = 0
for frame in stream.to_jax_frames(dtype="u8"):
    if count == 0:
        print(f"first frame: shape={frame.shape} dtype={frame.dtype} sum={int(frame.sum())}")
    count += 1
print(f"frames handed over: {count}")
