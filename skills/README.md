# Agent skills for Faery

This directory ships agent skills (SKILL.md format, agentskills.io
compatible) that help AI agents design event-processing pipelines with Faery,
so you can pull this repo and load pipeline-design knowledge straight into
your AI agent. Each skill is built **goal-first**: a runnable quickstart
pipeline on a real recording, a cheat sheet of defaults that work, the type
guardrails that keep the pipeline valid, an "it doesn't work" checklist, then
concepts and links to the full documentation.

The skills are organized around what users want to *do* ("I have a recording
of X and I need Y"), not around Faery's internals. The stream-type system is
taught inside each skill as guardrails, because it is what makes
LLM-designed pipelines fail fast and loudly instead of silently wrong.

## Quickstart: pick your goal, run one command

A bare clone plus `pip install -r skills/requirements.txt` (and `pip install
faery` if you have not installed the library yet) is enough. Run the commands
from the repo root — or, if you installed via `npx skills add` (which copies
each skill directory into your agent's skills folder, without the rest of the
repo), from the skill's own directory instead. Each SKILL.md gives both forms.

| I want to... | Run | Skill |
|---|---|---|
| render fixed-rate frames or a video from a recording (e.g. 13 ms frames, colorblind-friendly) | `python skills/render-frames/examples/render_13ms_frames.py` | `render-frames` |
| convert a recording between formats (e.g. .es to CSV) | `python skills/convert-formats/examples/convert_es_to_csv.py` | `convert-formats` |
| debug a pipeline that fails or behaves oddly (AttributeError, irregular frames) | `python skills/pipeline-troubleshooting/examples/diagnose_common_failures.py` | `pipeline-troubleshooting` |
| clean a recording (hot pixels) before analysis | `python skills/clean-recording/examples/remove_hot_pixels.py` | `clean-recording` |
| feed a recording into numpy / PyTorch / JAX / Norse | `python skills/feed-to-ml/examples/feed_numpy.py` | `feed-to-ml` |
| stream events over UDP or bound a live source | `python skills/live-streaming/examples/udp_loopback.py` | `live-streaming` |
| plot the event rate of a recording as a figure | `python skills/paper-figures/examples/event_rate_figure.py` | `paper-figures` |
| batch-process many recordings or time slices | `python skills/batch-process-dataset/examples/batch_convert.py` | `batch-process-dataset` |

The `feed-to-ml` skill also ships `feed_torch.py` and `feed_jax.py` examples;
they are skipped by the checker when torch/jax are not installed. Held back:
an `event-flow` skill (no flow operator exists in the library yet — see the
paper for what one would need to satisfy).

Every example prints its expected output, so you can tell in seconds whether
it worked. Generated files (e.g. `*.png`) land next to the scripts (gitignored).

## Available skills

| Skill | Covers | Source docs |
|---|---|---|
| `render-frames` | Fixed-rate frames and videos from recordings: `regularize` -> `render` -> `to_file`/`to_files`, decay/tau, colormaps, colorblindness simulation, stream-type guardrails | `docs/concepts.md`, `docs/quickstart.md`, `docs/python.md` |
| `convert-formats` | Converting recordings between `.es`/`.aedat4`/`.raw`/`.dat`/`.csv`, verifying roundtrips | `docs/inputs/files.md`, `docs/python.md`, `docs/cli.md` |
| `pipeline-troubleshooting` | Symptom -> cause -> fix for the common failures: infinite streams, missing `regularize`, sibling-class isinstance trap, packet-wise operations | `docs/concepts.md`, `docs/quickstart.md` |
| `clean-recording` | `filter_hot_pixels`, `filter_arbiter_saturation_lines`, polarity removal, the packet-wise caveat | `docs/concepts.md`, `docs/python.md` |
| `feed-to-ml` | `regularize` + DLPack exporters (`to_dlpack_frame/indices/sparse`) into numpy, PyTorch, JAX, Norse; batching and prefetch | `docs/tutorials/stream_to_pytorch.md`, `docs/python.md` |
| `live-streaming` | Camera/UDP infinite streams, `time_slice`/`event_slice`, UDP loopback, bounded-memory processing | `docs/inputs/udp.md`, `docs/inputs/cameras.md`, `docs/concepts.md` |
| `paper-figures` | `to_event_rate` + SVG output, kinectographs, color themes | `docs/python.md`, `docs/concepts.md` |
| `batch-process-dataset` | `@faery.task`, `JobManager`, content-hash skipping, output naming | `docs/batch.md`, `docs/cli.md`, `docs/python.md` |

`python skills/check_skills.py --examples` enforces: frontmatter schema,
unique names matching directories, `metadata.faery-version` matching
`pyproject.toml`, every example having a recorded `.expected` stdout with the
SKILL.md pinning its numeric output via `<!-- expect: ... -->` assertions,
quickstart paths existing in both forms, docs pointers existing with their
published URL beside them, and every `<!-- guardrail: Class.method -> Type -->`
assertion matching the declared return types in `python/faery/`. The example
check runs each `examples/*.py` and diffs stdout against the recording.

## Installing

### Mistral Vibe

Open this repo in Vibe and trust the folder when prompted: the `.vibe/skills`
symlink makes every skill in this directory a project skill, listed by
`/skills` and invocable as `/render-frames` etc.

On checkouts where the git symlink did not survive (e.g. Windows without
developer mode), point Vibe at the directory via `~/.vibe/config.toml`:

```toml
skill_paths = ["/abs/path/to/faery/skills"]
```

### Claude Code

Claude Code reads project skills from `.claude/skills/`, never from a
top-level `skills/`. Two ways in:

```bash
# in any project — installs into that project's .claude/skills/
npx skills add aestream/faery -a claude-code
#   ... add -g to install for every project (~/.claude/skills/)
#   ... add -s render-frames to take a single skill
```

Working *in this repo*, the tracked `.claude/skills -> ../skills` symlink
already does it: run `claude` here and `/render-frames` is available.

Prefer either of those to copying the directory. A copy is a snapshot that
stops tracking the library, which is the one failure these skills are built
to avoid — `npx skills add` re-run picks the current release up again.

### Other agentskills-compatible agents

```bash
npx skills add aestream/faery
```

The [skills CLI](https://github.com/vercel-labs/skills) discovers every
`SKILL.md` here, detects which agents you have, and writes each one into the
directory that agent reads.

## Contributing

See `skills/writing-skills.md` for the full contributor guide. The short version:

- One skill per user goal, not per library feature. Skills may only point at
  docs pages that exist; the checker verifies every pointer.
- Structure each SKILL.md goal-first: Quickstart (runnable example + expected
  output) -> cheat sheet -> type guardrails -> "it doesn't work" checklist ->
  concepts -> sources.
- Put runnable code in `examples/*.py` inside the skill directory. Each
  example needs a recorded `<script>.py.expected` stdout file, and the
  SKILL.md must pin verbatim `<!-- expect: ... -->` assertions for every
  numeric output line. Re-record with `python skills/check_skills.py --bless`
  after reviewing an intentional change; verify with
  `python skills/check_skills.py --examples`.
- Machine-check every type claim a skill makes with
  `<!-- guardrail: Class.method -> Type -->` comments; the checker verifies
  them against the declared return annotations in `python/faery/`.
- In SKILL.md, reference docs as `` `docs/<file>.md` — online: <URL> `` so the
  pointer resolves both in a clone and after `npx skills add` copies the skill
  out of the repo. Cite the Faery paper as a whole, without section labels
  (the paper is still under construction).
- Bump `metadata.faery-version` in every SKILL.md together with `version` in
  `pyproject.toml` on each release.

## License

LGPLv3.0, same as the library — see `LICENSE`.
