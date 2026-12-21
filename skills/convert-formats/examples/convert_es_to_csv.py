"""Convert an event recording between formats and verify the roundtrip.

Run from the repository root:

    python skills/convert-formats/examples/convert_es_to_csv.py

or from this skill's directory (e.g. after `npx skills add`):

    python examples/convert_es_to_csv.py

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

source = faery.events_stream_from_file(PATH)
events = source.to_array()
print(f"input: {PATH.name}, {len(events)} events")

with tempfile.TemporaryDirectory() as directory:
    csv_path = pathlib.Path(directory) / "converted.csv"
    source.to_file(csv_path)
    print(f"wrote {csv_path.name} ({csv_path.stat().st_size} bytes)")

    # Read the conversion back and verify nothing was lost.
    converted = faery.events_stream_from_file(csv_path).to_array()
    print(f"read back: {len(converted)} events")
    print(f"event count preserved: {len(converted) == len(events)}")
    print(f"first timestamp preserved: {converted['t'][0] == events['t'][0]}")
    print(f"last timestamp preserved: {converted['t'][-1] == events['t'][-1]}")
