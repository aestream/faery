# Writing and extending agent skills (contributor guide)

The skills in `skills/` ship to end users — via `npx skills add
aestream/faery`, or as project skills through the tracked `.vibe/skills` and
`.claude/skills` symlinks. `npx skills add` copies each *skill directory*
into the agent's skills folder, not the repo: so everything a skill points at
must resolve both inside a clone and standalone. This guide is for writing
skills; library-development conventions live in `docs/dev.md` (don't merge
the two documents).

## When to add a skill

- One skill per **user goal**, not per library feature. The trigger is a
  request like "I have a recording of X and I need Y" — if the goal needs a
  pipeline, a skill should exist for it. The stream-type system is taught
  inside goal skills as guardrails, not as standalone primer skills.
- Skills may only point at docs pages that exist in `docs/` — the checker
  verifies every pointer.

## SKILL.md format

Frontmatter:

- `name`: lowercase-hyphen slug, must equal the directory name.
- `description`: 1–1024 chars, trigger-rich — name the user goals AND failure
  modes ("render 13 ms frames from this recording", "frames come out at
  irregular intervals"), because this is the only text the model always sees
  when routing. Keep it install-agnostic: say "runnable example in this
  skill's `examples/`", not a repo-root path.
- `license: LGPL-3.0-only` and `metadata: {display-name: ...,
  faery-version: "..."}` (must match `version` in `pyproject.toml`).

Body structure (goal-first, for impatient users):

1. **Quickstart** — the runnable command(s) and the expected output, verbatim.
2. **Cheat sheet** — defaults/decisions table that works out of the box.
3. **Type guardrails** — what the pipeline may do next, given the current
   stream type. Machine-check every transition claim (see below).
4. **"It doesn't work" checklist** — symptom -> likely cause -> fix.
5. **Concepts in five bullets.**
6. **Sources (read for depth)** — dual pointers, see below.

## Pointers must survive installation

- Docs pointers are dual:
  `` `docs/<file>.md` — online: https://aestream.github.io/faery/<slug>/ ``
  The repo path serves clone users and the static checker; the URL serves
  everyone else and never dangles. **Every** mention of a docs page needs the
  URL beside it on the same line, prose included — not just the entries under
  *Sources* — because a bare `docs/x.md` is a dead pointer for anyone who
  installed the skill. The checker verifies both directions (file exists, URL
  on the same line).
- Cite the Faery paper (*Faery: a lazy algebra for event streams with bounded
  memory*) as a whole, with a single link — **without section labels**: the
  paper is still under construction and its labels may change.
- Quickstart commands are given twice:
  `python skills/<name>/examples/x.py` (repo root) and
  `python examples/x.py` (the skill's own directory). Both paths are checked
  to exist.

## Examples

- `examples/*.py` inside the skill directory. They must run from a bare clone
  with `pip install -r skills/requirements.txt` plus `pip install faery`.
  Use the recordings in `tests/data/`; if the skill may be copied out of the
  repo, download the recording as a fallback (see
  `skills/render-frames/examples/render_13ms_frames.py` for the pattern).
- **Optional dependencies**: an example may require torch, jax, or norse.
  The checker skips examples that fail with `ModuleNotFoundError` for one of
  those (allowlist in `check_skills.py`), so heavy frameworks stay out of
  `skills/requirements.txt`. Any other import error still fails. See
  `skills/feed-to-ml/examples/` for the pattern: a numpy-only core example
  that always runs, plus per-framework variants that skip when missing.
- **No environment-dependent output**: do not print device/backend names
  (`cpu` vs `cuda`), absolute paths, or timings — the `.expected` comparison
  is byte-for-byte and must hold on any machine. Print semantic values
  (shapes, counts, sums) instead.
- Record stdout: review the diff, then `python skills/check_skills.py
  --bless`. Verify: `python skills/check_skills.py --examples`, or `pytest
  tests/test_skills.py` (skips the example run when faery is not importable).
- Pin every advertised number with `<!-- expect: ... -->` — every line of the
  recording that contains digits must appear verbatim as an assertion in the
  SKILL.md. The checker enforces both directions. numpy is pinned in
  `skills/requirements.txt` because the `.expected` comparison is
  byte-for-byte; bump the pin and re-record together.
- Generated files (`skills/*/examples/*.png`, downloaded recordings) are
  gitignored; the recorded `examples/*.py.expected` files are not. Examples
  that write output files should use `tempfile.TemporaryDirectory()` so
  nothing is left behind.

## Guardrails are machine-checked

Type claims in a skill go in HTML comments:

    <!-- guardrail: FiniteEventsStream.regularize -> FiniteRegularEventsStream -->

The checker parses `python/faery/` with `ast` and verifies that the declared
return annotation of `Class.method` matches `Type` (searching the class body
and its same-file bases, so mixin-defined methods resolve too). Comparison
uses the outermost type name, ignoring module qualifiers and generic
parameters: `frame_stream.FiniteRegularFrameStream` matches
`FiniteRegularFrameStream`, and `collections.abc.Iterator[numpy.ndarray]`
matches `Iterator`. This checks the *declared* types — what IDEs and LLMs
see — including methods that are rebound at runtime by `events_stream.bind`.
If you change a method's return type, every skill asserting the old type
fails the check.

Two subtleties worth knowing when writing guardrails:

- The four stream classes (`EventsStream`, `FiniteEventsStream`,
  `RegularEventsStream`, `FiniteRegularEventsStream` — and the frame
  equivalents) are **siblings, not subclasses**: a finite stream is not an
  instance of `EventsStream`. The paper's subtyping order lives in the generic
  classes in `python/faery/stream.py`. Skills must not tell users to test
  `isinstance(stream, faery.EventsStream)`.
- Some operations do not fail loudly when misused: `render` without
  `regularize` renders one frame per packet (irregular output) instead of
  raising. Document these in the "it doesn't work" checklist.

## Fused links with the docs

Skills and `docs/` tutorials serve different audiences and must not duplicate
content: skills are what an agent loads (routing, guardrails, minimal
runnable quickstart); tutorials are narrative deep dives for humans. The
links between them are fused in both directions:

- Skills point at tutorials/docs with dual pointers (see above) — the
  checker verifies every pointer.
- Tutorials that overlap a skill get a callout pointing at the skill (see
  the note in `docs/tutorials/stream_to_pytorch.md` referencing
  `feed-to-ml`), so humans and agents find each other from either side.
- **One canonical artifact per pipeline**: where a tutorial and a skill
  would cover the same pipeline, the skill's `examples/*.py` is the
  canonical runnable script and the tutorial references it rather than
  re-implementing it. The tutorial keeps the narrative; the script keeps
  the executable truth; the `.expected` recording pins the numbers in one
  place.
- Skills never duplicate tutorial prose.

## What the checker enforces (skills/check_skills.py)

Frontmatter schema; unique names matching directories; `metadata.faery-version`
== `version` in `pyproject.toml`; `skills/README.md` indexes every skill;
every example has a `.expected` and every digit-containing recording line is
pinned by an `expect` assertion (and every assertion appears in a recording);
both quickstart path forms exist; every docs pointer exists and carries its
URL on the same line; every guardrail assertion matches the declared return
annotation in `python/faery/`.

`--examples` additionally runs each example and diffs stdout against the
recording (skipped when faery is not importable; examples needing torch,
jax, or norse are skipped when those are missing). `pytest
tests/test_skills.py` runs both parts.

## Release ritual

Bump `version` in `pyproject.toml` and every skill's `metadata.faery-version`
together; re-bless `.expected` files if any example output changed.
