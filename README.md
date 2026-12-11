# APEN

A small Python/NumPy prototype for time-causal residual memory: store observed residuals and use nearby historical contexts to correct an external prediction.

## Quick start

From a fresh checkout, in a virtual environment:

```bash
python -m pip install -e '.[dev]'
python -m examples.residual_memory_demo
python -m pytest -q -W error tests/
```

Expected demonstration: the first prediction uses no memory, later predictions use only earlier observations, and a same-tick query after ingestion is rejected.

## Explore the code

- [Residual weighting and retrieval](apen_event_residual/memory.py)
- [Chronological V2 memory](apen_event_residual/causal_memory_v2.py)
- [Runnable example](examples/residual_memory_demo.py)
- [Source history and test receipt](COMPUTATIONAL_GUIDE.md)

**Status:** [46 tests and 146 subtests passed](https://github.com/build-the-future-11/APEN/actions/runs/48758175565). This is the prospective engineering prototype, not a complete reproduction of the original PDE forecasting project. [Research status](RESEARCH_STATE.md) · [Full project reference](PROJECT_REFERENCE.md)
