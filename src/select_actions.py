"""Choose at most one package per segment, subject to a single budget."""

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp


def solve(candidates: pd.DataFrame, budget: float) -> pd.DataFrame:
    if not np.isfinite(budget) or budget < 0:
        raise ValueError("Expected a non-negative finite budget")
    cand = candidates.copy()
    if cand.empty:
        return cand
    if (
        cand[["idx", "package"]].isna().any().any()
        or cand.duplicated(["idx", "package"]).any()
    ):
        raise ValueError("Each site and package pair must be unique and identified")
    values = cand[["cost", "benefit"]].to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid cost or benefit")
    sites = list(dict.fromkeys(cand["idx"]))
    site_pos = {s: k for k, s in enumerate(sites)}
    A = np.zeros((len(sites), len(cand)))
    for j, idx in enumerate(cand["idx"]):
        A[site_pos[idx], j] = 1.0

    c = -cand["benefit"].to_numpy()
    constraints = [
        LinearConstraint(A, -np.inf, 1.0),  # <=1 per site
        LinearConstraint(cand["cost"].to_numpy()[None, :], -np.inf, budget),
    ]
    res = milp(
        c=c,
        constraints=constraints,
        integrality=np.ones(len(cand)),
        bounds=Bounds(0, 1),
        options={"disp": False},
    )
    if not res.success:
        raise RuntimeError(res.message)
    return cand.loc[res.x > 0.5].copy()
