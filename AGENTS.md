# AGENTS.md — working on this repo

This repo is **Faery**, a stream processing library for neuromorphic
event-based data: a Rust core (pyo3 bindings in `src/`) with a Python layer
(`python/faery/`), published as the `faery` package.

## Layout

- `src/` — Rust extension modules (decoders/encoders, rendering, DLPack).
- `python/faery/` — Python package: stream types (`events_stream.py`,
  `frame_stream.py`, `stream.py`), filters (`events_filter.py`,
  `frame_filter.py`, `events_render.py`), inputs/outputs, CLI (`cli/`).
- `tests/` — pytest suite; `tests/data/` holds sample recordings used by
  tests and skill examples.
- `docs/` — MyST documentation, published at https://aestream.github.io/faery.
- `skills/` — agent skills (SKILL.md format) that teach AI agents to design
  pipelines; `skills/check_skills.py` validates them.
- `skills/writing-skills.md` — contributor guide for skills.
- `examples/` — standalone Python examples.

## Stream types are a public interface

The four stream classes per payload (`EventsStream`, `FiniteEventsStream`,
`RegularEventsStream`, `FiniteRegularEventsStream`, and the frame
equivalents) encode finiteness x regularity, and which methods exist on which
class is the library's core guarantee. The classes are **siblings, not
subclasses** — the subtyping order lives in the generic classes in
`python/faery/stream.py`. Methods are declared as stubs with return
annotations in `events_stream.py`/`frame_stream.py` and rebound at runtime by
`bind`; the declared annotations are what IDEs, LLMs, and the skill checker
see. Never change a method's availability or declared return type without
grepping `skills/` for guardrail assertions that mention it.

Methods on the shared `Output` mixin (e.g. `to_dlpack_*`, `to_torch_frames`)
are declared once with real bodies and exist on all stream types.
Optional-dependency imports inside them must stay function-local with
`# type: ignore` (the pattern in `event_camera_input.py`), so importing faery
never imports torch/jax/camera drivers; their return annotations use
`typing.Any` rather than framework types for the same reason.

## Agent skills

- Writing or extending a skill? See `skills/writing-skills.md` (pointer
  conventions, example/.expected workflow, guardrail assertions, what the
  checker enforces).
- One skill per user goal, structured goal-first: Quickstart (runnable
  `examples/*.py`) -> cheat sheet -> type guardrails -> "it doesn't work"
  checklist -> concepts -> sources. Do not write primer skills about library
  internals; teach the type system inside goal skills as guardrails.
- Type claims go in `<!-- guardrail: Class.method -> Type -->` comments,
  verified by `skills/check_skills.py` against the declared return annotations
  in `python/faery/`.
- Numbers a skill advertises go in `<!-- expect: ... -->` comments, verified
  against the examples' recorded stdout.
- Every skill's `metadata.faery-version` must equal `version` in
  `pyproject.toml` — bump both together on release.
- Validate with `python skills/check_skills.py --examples` or
  `pytest tests/test_skills.py` (the example run is skipped when faery is not
  importable).

## Checks and builds

- `pytest tests/` — the Python test suite (includes `tests/test_skills.py`).
- `maturin develop` — build the Rust extension into the active venv (see
  `docs/dev.md` for setup, formatting, and linting).
- `python skills/check_skills.py [--examples] [--bless]` — validate skills,
  run skill examples, or re-record expected outputs.
