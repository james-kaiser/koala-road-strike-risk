"""Run the offline example. No NSW records or real-world parameters are loaded."""

import numpy as np
import pandas as pd

from src.rank_hurdle import predict, recent_tier
from src.select_actions import solve
from src.validate_risk import block_bootstrap_delta, capture_at_k


def synthetic_network(seed=731):
    rng = np.random.default_rng(seed)
    years = np.arange(2011, 2026)
    blocks = np.repeat(np.arange(30), 10)
    # Nearby links share part of their reporting rate.
    rate = rng.lognormal(-2.6, 0.9, len(blocks)) * rng.lognormal(0, 0.5, 30)[blocks]
    counts = rng.poisson(rate[:, None], size=(len(blocks), len(years)))
    return pd.DataFrame(counts, columns=years), blocks


def backtest(counts, blocks):
    for cutoff in (2018, 2020, 2022, 2024):
        history = counts.loc[:, counts.columns < cutoff]
        scores, _ = predict(history, cutoff)
        tier = recent_tier(history, cutoff)
        baseline = history.sum(axis=1).to_numpy()
        observed = counts[[cutoff, cutoff + 1]].sum(axis=1).to_numpy()
        delta, low, high = block_bootstrap_delta(
            observed, scores, baseline, blocks, k=20
        )
        rates = [capture_at_k(x, observed, 20) for x in (baseline, tier, scores)]
        yield (
            f"{cutoff}–{cutoff + 1}  {observed.sum():7d}  "
            + "  ".join(f"{rate:7.1%}" for rate in rates)
            + f"  {100 * delta:+6.2f}   [{100 * low:+6.2f}, {100 * high:+6.2f}]"
        )


def example_packages(scores):
    # Arbitrary costs and effects to illustrate the constraint, not field estimates.
    return pd.DataFrame(
        [
            (i, name, cost + i % 3, score * fraction)
            for i, score in enumerate(scores)
            for name, cost, fraction in [("A", 4, 0.15), ("B", 9, 0.30)]
        ],
        columns=["idx", "package", "cost", "benefit"],
    )


if __name__ == "__main__":
    counts, blocks = synthetic_network()
    print(
        "Synthetic data only. Capture@20. Delta = model minus history (percentage points)"
    )
    print("Period     Reports  History     Tier    Model   Delta   95% block interval")
    for row in backtest(counts, blocks):
        print(row)
    scores, _ = predict(counts.loc[:, :2023], 2024)
    selected = solve(example_packages(scores), budget=60)
    print(
        f"Example allocation: {len(selected)} sites, {selected.cost.sum()}/60 budget units"
    )
