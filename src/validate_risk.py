import numpy as np


def capture_at_k(score: np.ndarray, y: np.ndarray, k: int) -> float:
    score = np.asarray(score, dtype=float)
    y = np.asarray(y, dtype=float)
    if score.shape != y.shape or score.ndim != 1:
        raise ValueError("score and y must be aligned one-dimensional arrays")
    if not np.isfinite(score).all() or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Expected finite scores and non-negative finite observations")
    if not y.sum():
        return float("nan")
    k = min(max(int(k), 0), len(score))
    if k == 0:
        return 0.0
    cutoff = np.partition(score, len(score) - k)[len(score) - k]
    above = score > cutoff
    tied = score == cutoff
    n_tied_slots = k - int(above.sum())
    captured = y[above].sum() + (n_tied_slots / int(tied.sum())) * y[tied].sum()
    return float(captured / y.sum())


def block_bootstrap_delta(
    y: np.ndarray,
    candidate: np.ndarray,
    baseline: np.ndarray,
    blocks: np.ndarray,
    *,
    k: int = 100,
    seed: int = 731,
    draws: int = 1000,
) -> tuple[float, float, float]:
    """Paired percentile interval for tie-neutral top-k capture delta."""
    y, candidate, baseline, blocks = (
        np.asarray(x) for x in (y, candidate, baseline, blocks)
    )
    if not (len(y) == len(candidate) == len(baseline) == len(blocks)):
        raise ValueError("bootstrap inputs must have the same length")
    if draws < 1:
        raise ValueError("draws must be positive")
    uniq = np.unique(blocks)
    rng = np.random.default_rng(seed)
    delta = capture_at_k(candidate, y, k) - capture_at_k(baseline, y, k)
    if np.isnan(delta):
        return delta, delta, delta
    members = {b: np.flatnonzero(blocks == b) for b in uniq}
    samples = np.empty(draws)
    for j in range(draws):
        chosen = rng.choice(uniq, size=len(uniq), replace=True)
        ix = np.concatenate([members[b] for b in chosen])
        samples[j] = capture_at_k(candidate[ix], y[ix], k) - capture_at_k(
            baseline[ix], y[ix], k
        )
    lo, hi = np.nanquantile(samples, [0.025, 0.975])
    return float(delta), float(lo), float(hi)
