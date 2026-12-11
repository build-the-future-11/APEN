"""AI-assisted maintenance example (2026-12-11), not scientific evidence.

Run from an installed source checkout:
    python -m examples.residual_memory_demo
"""

from apen_event_residual import EpisodicResidualMemoryV2


def main() -> None:
    """Show bounded memory and prediction-before-ingestion on invented data."""
    memory = EpisodicResidualMemoryV2(key_dim=1, capacity=2, top_k=1, gain=0.5)
    for tick, baseline, target in [(0, 10.0, 14.0), (1, 10.0, 16.0), (2, 10.0, 18.0)]:
        result = memory.predict(key=[0.0], baseline=baseline, at_time=tick)
        print(
            f"tick={tick} baseline={result.baseline:.1f} "
            f"corrected={result.corrected:.1f} "
            f"eligible={result.eligible_entries} used={result.used_entries}"
        )
        memory.observe(
            key=[0.0],
            residual=target - baseline,
            available_at=tick,
            observed_at=tick,
        )
    # A same-tick query after ingestion must fail rather than reconstruct history.
    try:
        memory.predict(key=[0.0], baseline=10.0, at_time=2)
    except ValueError as exc:
        print(f"Ordering guard: {exc}")
    else:
        raise RuntimeError("Chronological ordering guard failed")


if __name__ == "__main__":
    main()
