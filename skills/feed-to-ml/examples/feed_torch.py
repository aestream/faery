"""Hand regularized event packets to PyTorch via DLPack; rebuild frames on device.

Run from the repository root:

    python skills/feed-to-ml/examples/feed_torch.py

or from this skill's directory (e.g. after `npx skills add`):

    python examples/feed_torch.py

Requires: pip install faery numpy torch
"""

import pathlib
import urllib.request

import torch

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

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# to_torch_frames is a convenience wrapper around to_dlpack_frame: each packet
# is rasterized and imported into torch via DLPack, moved to device in one step.
stream = faery.events_stream_from_file(PATH).regularize(frequency_hz=60.0)
width, height = stream.dimensions()
print(f"stream: {width}x{height} at 60 Hz")

count = 0
for frame in stream.to_torch_frames(dtype="u8", device=DEVICE):
    if count == 0:
        print(f"first frame: shape={tuple(frame.shape)} sum={int(frame.sum())}")
    count += 1
print(f"frames handed over: {count}")
