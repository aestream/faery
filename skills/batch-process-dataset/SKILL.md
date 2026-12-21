---
name: batch-process-dataset
description: >-
  Load when the user wants to process many recordings or time slices at once
  (e.g. "convert my whole folder of recordings", "trim every file in my
  dataset", "run the same pipeline over 100 files overnight", "re-run only
  what changed"), or when batch jobs re-run everything or collide on output
  names. Quickstart: `examples/batch_convert.py`. Covers the task decorator,
  JobManager, content-hash skipping, and output naming.
license: LGPL-3.0-only
metadata: {display-name: "Batch processing", faery-version: "0.7.1"}
---

# Batch processing — run pipelines over many recordings and slices

## Quickstart (pip install faery numpy is enough)

    python skills/batch-process-dataset/examples/batch_convert.py   # from the repo root
    python examples/batch_convert.py                                # from this skill's directory

Expected (deterministic), verbatim:

    jobs: 2
    first run: 0 tasks skipped
    second run: 2 tasks skipped
    output: dvs_00-00-00.000000_00-00-00.500000_to-csv.csv
    output: second-half_00-00-00.500000_00-00-01.000000_to-csv.csv

<!-- expect: jobs: 2 -->
<!-- expect: first run: 0 tasks skipped -->
<!-- expect: second run: 2 tasks skipped -->
<!-- expect: output: dvs_00-00-00.000000_00-00-00.500000_to-csv.csv -->
<!-- expect: output: second-half_00-00-00.500000_00-00-01.000000_to-csv.csv -->

## Cheat sheet — defaults that work

| task | how |
|---|---|
| define a task | `@faery.task(suffix=".csv", name="to-csv")` on a function `(input, output, start, end)` |
| create jobs | `manager = faery.JobManager(output_directory=...)`; `manager.add(input=..., start=..., end=..., tasks=[...])` |
| distinct slices of one file | vary `start`/`end`, or pass `nickname=` — jobs are keyed by (name, start, end) |
| run | `manager.run()`; pass `force=True` to ignore the cache |
| incremental re-runs | automatic: tasks are content-hashed; unchanged tasks are skipped (recorded in `metadata.toml`) |
| output names | `<job>_<start>_<end>_<task><suffix>` under the output directory |

## Type guardrails — what the pipeline may do next

<!-- guardrail: FiniteEventsStream.time_slice -> FiniteEventsStream -->

- Tasks receive `(input, output, start, end)`; slicing a file input keeps it
  finite, so `to_file`/`to_array` remain available inside the task.
- Job identity is (name, start, end): two jobs with the same triplet raise —
  use `nickname` to disambiguate slices of the same file.
- Task identity is a hash of the function source: edit the task and the next
  run re-executes it; leave it unchanged and it is skipped.

## "It doesn't work" checklist

- **"Two jobs have the same name..."** -> same file + same start/end twice;
  pass a distinct `nickname` or different time range.
- **Everything re-runs** -> the task function source changed (hash includes
  the code), or `metadata.toml` was deleted; check both.
- **Nothing re-runs after an edit** -> the edit did not change the function
  source hash (e.g. only comments outside the function); force with
  `manager.run(force=True)`.
- **Outputs collide** -> output names derive from job name + time range +
  task name; make them unique via `nickname`.
- **Progress output pollutes logs** -> `JobManager.run()` prints ANSI-formatted
  progress; capture stdout if you need clean logs (as the example does).

## Concepts in five bullets

- A task is a named function over (input, output, start, end); a job binds a
  input slice to a list of tasks.
- The job manager writes outputs under a per-job directory and records task
  hashes in `metadata.toml`.
- Content-hash skipping makes re-runs incremental: only changed tasks
  re-execute.
- Time slices let one recording fan out into many jobs (e.g. per-second
  chunks) without copying data.
- Batch processing composes with every other skill: the task body is an
  ordinary faery pipeline.

## Sources (read for depth)

- `docs/batch.md` — batch processing — online: https://aestream.github.io/faery/batch/
- `docs/cli.md` — command-line batch usage — online: https://aestream.github.io/faery/cli/
- `docs/python.md` — Python API overview — online: https://aestream.github.io/faery/python/
