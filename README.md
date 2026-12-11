# APEN

This prototype stores errors from past predictions and retrieves similar errors to correct later predictions. It only uses information that was already available at the time of prediction.

```bash
python -m pip install -e '.[dev]'
python -m examples.residual_memory_demo
python -m pytest -q -W error tests/
```

Start with [memory.py](apen_event_residual/memory.py) and [causal_memory_v2.py](apen_event_residual/causal_memory_v2.py). The [example](examples/residual_memory_demo.py) shows how the memory behaves on a small chronological stream.

This is a standalone NumPy prototype, not the full historical PDE forecasting model.

[Tests and development history](COMPUTATIONAL_GUIDE.md) · [Research notes](RESEARCH_STATE.md) · [Detailed documentation](PROJECT_REFERENCE.md)
