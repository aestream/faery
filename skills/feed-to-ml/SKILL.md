---
name: feed-to-ml
description: >-
  Load when the user wants to feed event data into a machine learning
  framework (e.g. "stream my recording into PyTorch", "hand events to JAX on
  the GPU", "feed my Norse SNN classifier from a file", "train on event data
  without copying arrays around"), or when handoff is slow or memory-hungry.
  Quickstart: `examples/feed_numpy.py` (numpy), `examples/feed_torch.py`
  (PyTorch, via the `to_torch_frames` sugar), `examples/feed_jax.py` (JAX,
  via `to_jax_frames`). Covers regularize, the DLPack exporters and their
  torch/jax sugar wrappers, and representation choices.
license: LGPL-3.0-only
metadata: {display-name: "Feed to ML frameworks", faery-version: "0.7.1"}
---

# Feed to ML — hand event packets to numpy, PyTorch, JAX (and Norse)

## Quickstart (pip install faery numpy is enough for the numpy example)

    python skills/feed-to-ml/examples/feed_numpy.py   # from the repo root
    python examples/feed_numpy.py                     # from this skill's directory

Expected (deterministic), verbatim:

    stream: 320x240 at 60 Hz
    first frame: shape=(2, 240, 320) dtype=uint8 sum=81873
    frames handed over: 60

The PyTorch and JAX variants (require `pip install torch` / `pip install jax`;
both use the sugar methods `to_torch_frames` / `to_jax_frames`):

    python skills/feed-to-ml/examples/feed_torch.py
    python skills/feed-to-ml/examples/feed_jax.py

Expected, verbatim (torch):

    stream: 320x240 at 60 Hz
    first frame: shape=(2, 240, 320) sum=81873
    frames handed over: 60

Expected, verbatim (jax):

    stream: 320x240 at 60 Hz
    first frame: shape=(2, 240, 320) dtype=uint8 sum=81873
    frames handed over: 60

<!-- expect: stream: 320x240 at 60 Hz -->
<!-- expect: first frame: shape=(2, 240, 320) dtype=uint8 sum=81873 -->
<!-- expect: first frame: shape=(2, 240, 320) sum=81873 -->
<!-- expect: frames handed over: 60 -->

## Cheat sheet — defaults that work

| task | how |
|---|---|
| fixed-rate packets | `stream.regularize(frequency_hz=60.0)` — needed when frame timing matters |
| torch frames (sugar) | `stream.to_torch_frames(dtype="u8", device="cuda")` — yields `(2, H, W)` torch tensors |
| torch indices (sugar) | `stream.to_torch_indices(device="cuda")` — yields flat int32 index tensors; rebuild frames with one `index_add_` |
| jax frames (sugar) | `stream.to_jax_frames(dtype="u8")` — yields `(2, H, W)` JAX arrays |
| dense frames, any framework | `to_dlpack_frame(dtype="u8")` yields `(2, H, W)` polarity-split frames via DLPack |
| minimal upload | `to_dlpack_indices()` yields one flat int32 index per event; rebuild with `index_add_` (torch) on device |
| raw fields | `to_dlpack_sparse(fields=("t", "x", "y", "p"))` when you need timestamps |
| numpy consumer | `numpy.from_dlpack(packet)` (numpy >= 1.23) |
| other DLPack consumers | `torch.from_dlpack(packet)`, `jax.dlpack.from_dlpack(packet)`, TensorFlow, CuPy |
| Norse / SNN | `to_torch_frames()` then feed your `norse.torch` cell per packet |
| batching | `batch_events=` / `windows_per_batch=` on the exporters; `prefetch=` for a background thread |
| pinned-buffer async upload | use `to_dlpack_frame(out=...)` directly — the sugar deliberately does not expose buffer reuse |

The sugar methods (`to_torch_frames`, `to_torch_indices`, `to_jax_frames`)
are thin wrappers around the DLPack exporters with identical semantics; torch
and jax are imported lazily inside them, so both remain optional dependencies
of faery. Their `device` argument is passed straight through to
`from_dlpack`, so the host-to-device transfer happens in one step.

## Type guardrails — what the pipeline may do next

<!-- guardrail: FiniteEventsStream.regularize -> FiniteRegularEventsStream -->
<!-- guardrail: FiniteRegularEventsStream.to_dlpack_frame -> Iterator -->
<!-- guardrail: FiniteRegularEventsStream.to_dlpack_indices -> Iterator -->
<!-- guardrail: FiniteRegularEventsStream.to_torch_frames -> Iterator -->
<!-- guardrail: FiniteRegularEventsStream.to_torch_indices -> Iterator -->
<!-- guardrail: FiniteRegularEventsStream.to_jax_frames -> Iterator -->

- The exporters and their sugar wrappers are declared on the shared `Output`
  mixin, so they exist on every stream type — including irregular and
  infinite ones. They iterate packets one at a time, so memory stays bounded
  regardless of recording length; but on an irregular stream each packet
  becomes one frame with irregular timing (same silent caveat as `render`).
  Regularize first when frame timing matters.
- The sugar methods are pure convenience: identical semantics to the raw
  exporters, with the framework import done lazily inside the method.
- A file input is finite; a camera/UDP input is infinite — the handoff loop
  runs forever until you slice or stop it. Slice with `time_slice` when you
  need a dataset pass.

## "It doesn't work" checklist

- **Frames arrive at irregular intervals** -> `to_dlpack_frame` works on
  irregular streams too (one frame per packet, no error); call
  `regularize(frequency_hz=...)` first when you need fixed-rate frames.
- **Handoff is slow** -> use `to_dlpack_indices` (4 bytes/event) instead of
  dense frames; move to device with one `.to(device)` per packet; enable
  `prefetch=`.
- **Memory grows over a long recording** -> you are collecting instead of
  iterating; keep the loop packet-by-packet.
- **ModuleNotFoundError on `to_torch_frames` / `to_jax_frames`** -> the
  framework is not installed; the sugar imports it lazily, so
  `pip install torch` / `pip install jax` fixes it. faery itself imports
  fine without either.
- **Model expects dense frames but you have indices** -> rebuild with
  `index_add_` (torch) after `to_torch_indices()`, or use
  `to_torch_frames()` / `to_dlpack_frame()` directly.
- **Results differ from training** -> check the packet rate matches what the
  model was trained with; event-to-frame binning changes with frequency.

## Concepts in five bullets

- ML frameworks consume dense tensors; faery bridges the gap by
  regularizing events into fixed-duration packets and exposing them via
  DLPack, a zero-copy tensor-sharing protocol.
- Three representations: dense frames (`to_dlpack_frame`), flat indices
  (`to_dlpack_indices`), raw fields (`to_dlpack_sparse`).
- Iterating packets keeps memory bounded — the stream never materializes.
- The packet rate is a model hyperparameter: it defines the temporal
  resolution the network sees.
- Norse and other PyTorch-based SNN libraries consume the torch tensors
  directly, one packet per step.

## Sources (read for depth)

- `docs/tutorials/stream_to_pytorch.md` — full notebook: streaming into PyTorch and JAX — online: https://aestream.github.io/faery/tutorials/stream_to_pytorch/
- `docs/python.md` — Python API overview — online: https://aestream.github.io/faery/python/
- The Faery paper, *Faery: a lazy algebra for event streams with bounded
  memory* — bounded-memory guarantees for streaming handoff — online: https://github.com/aestream/faery
