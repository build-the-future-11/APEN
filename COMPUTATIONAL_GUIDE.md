# APEN — chronological residual-memory prototype

## Scope
Bounded nearest-context correction of an external baseline, implemented in Python/NumPy with explicit chronological admission and exact rational weight accumulation.

## Source tour (pre-maintenance snapshot)

- [Residual retrieval](https://github.com/build-the-future-11/APEN/blob/b5018c3c1765fc8e42ce852fb8b1b612f4b0432c/apen_event_residual/memory.py)
- [Forward-only time ordering](https://github.com/build-the-future-11/APEN/blob/b5018c3c1765fc8e42ce852fb8b1b612f4b0432c/apen_event_residual/causal_memory_v2.py)
- [Extreme numerical ranges](https://github.com/build-the-future-11/APEN/blob/b5018c3c1765fc8e42ce852fb8b1b612f4b0432c/tests/test_weight_range.py)
- [Ordering and failure atomicity](https://github.com/build-the-future-11/APEN/blob/b5018c3c1765fc8e42ce852fb8b1b612f4b0432c/tests/test_memory_v2.py)

## How to inspect
`python -m pip install -e '.[dev]'` then `python -m pytest -q`. The separate maintenance example is `python -m examples.residual_memory_demo`.

## Recorded Git provenance
- GitHub repository creation: 2026-09-28 (not a completion or invention date).
- Source snapshot inspected: [b5018c3c1765](https://github.com/build-the-future-11/APEN/commit/b5018c3c1765fc8e42ce852fb8b1b612f4b0432c), 2026-11-19, GitHub author account `build-the-future-11`.
- File history for `apen_event_residual/memory.py`: the earliest entry returned by the file-history query is [8114be990d23](https://github.com/build-the-future-11/APEN/commit/8114be990d23aab1db4ba2c4a78f0d86bfa45db2) (2026-10-10, author `build-the-future-11`, message: Add bounded time-causal APEN successor residual memory).
- Most recent entry for that file in the same query: [55cca70f1b1c](https://github.com/build-the-future-11/APEN/commit/55cca70f1b1cdefb039ab72f7d65475c53476fc1) (2026-11-09, author `build-the-future-11`).
- [Full repository history](https://github.com/build-the-future-11/APEN/commits/main/) remains the authoritative record; public Git author accounts, existing contributor records and disclosed AI/tool assistance are not proof of sole human authorship. No historical identity or credit has been changed.

## Research and engineering boundaries
The public prototype is not the full original PDE forecasting implementation. Historical negative APEN outcomes remain separate; do not cite the prototype as a reproduction or trained neural architecture.

## Maintenance verification (2026-12-11)
Python 3.12.16 / NumPy 2.3.5: 31 chronological/numerical unittest cases, 5 exact-weight unittest cases, and 1 new package API case passed. The nine pytest-only legacy checks were not run locally because pytest was unavailable. The subsequent [exact-head GitHub Actions run](https://github.com/build-the-future-11/APEN/actions/runs/48758175565) executed the full suite under Python 3.11: **46 tests and 146 subtests passed** with warnings treated as errors. PR #12 was then merged.

This navigation document and any new maintenance changes dated 2026-12-11 were prepared with AI assistance. They are not evidence of pre-existing human programming contributions; the pinned source history above can be inspected independently.
