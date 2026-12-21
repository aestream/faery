"""Batch-convert time slices of a recording with the task/job system.

Run from the repository root:

    python skills/batch-process-dataset/examples/batch_convert.py

or from this skill's directory (e.g. after `npx skills add`):

    python examples/batch_convert.py

Requires: pip install faery numpy
"""

import contextlib
import io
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


@faery.task(suffix=".csv", name="to-csv")
def to_csv(input, output, start, end):
    """Convert one time slice of a recording to CSV."""
    faery.events_stream_from_file(input).time_slice(start, end).to_file(output)


with tempfile.TemporaryDirectory() as directory:
    manager = faery.JobManager(output_directory=pathlib.Path(directory))
    manager.add(input=PATH, start=0 * faery.s, end=0.5 * faery.s, tasks=[to_csv])
    manager.add(
        input=PATH,
        start=0.5 * faery.s,
        end=1.0 * faery.s,
        tasks=[to_csv],
        nickname="second-half",
    )
    print(f"jobs: {len(manager.jobs)}")

    # JobManager.run() prints progress with ANSI formatting; capture it and
    # report deterministic summaries instead.
    first_run = io.StringIO()
    with contextlib.redirect_stdout(first_run):
        manager.run()
    print(f"first run: {first_run.getvalue().count('skipped')} tasks skipped")

    # Tasks are content-hashed: re-running skips tasks whose code and inputs
    # have not changed (recorded in metadata.toml next to the outputs).
    second_run = io.StringIO()
    with contextlib.redirect_stdout(second_run):
        manager.run()
    print(f"second run: {second_run.getvalue().count('skipped')} tasks skipped")

    outputs = sorted(p.name for p in pathlib.Path(directory).rglob("*.csv"))
    for name in outputs:
        print(f"output: {name}")
