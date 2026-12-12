# APEN · Learning from past forecast errors

APEN stores the difference between an observed value and a baseline forecast. When a similar situation recurs, the model uses past errors to adjust the new forecast. The key constraint is timing. An observation can influence a forecast only after it becomes available.

This repository contains the standalone NumPy prototype. The historical PDE forecasting experiments are outside its scope.

## Try the three-step example

From the repository root with Python 3.10 or newer, run

```bash
python -m pip install -e '.[dev]'
python -m examples.residual_memory_demo
python -m pytest -q -W error tests/
```

The [example](examples/residual_memory_demo.py) keeps the baseline at 10. At the first step the memory is empty, so the prediction stays at 10. The observed value is 14. At the next step, the model adds half of the previous error, giving **10 + 0.5 × (14 − 10) = 12**.

The final ordering warning is intentional. The demo tries to predict again after recording the outcome for that same step. The [chronological guard](apen_event_residual/causal_memory_v2.py) rejects the request to prevent leakage.

[Residual retrieval](apen_event_residual/memory.py) · [Tests and development history](COMPUTATIONAL_GUIDE.md) · [Research notes](RESEARCH_STATE.md) · [Detailed documentation](PROJECT_REFERENCE.md)
