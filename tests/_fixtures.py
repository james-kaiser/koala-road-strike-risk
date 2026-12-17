"""Shared fixtures for the offline regression checks."""

import pandas as pd


def counts():
    counts = pd.DataFrame(0.0, index=range(60), columns=range(2012, 2027))
    counts.loc[:14, 2014:2023] = 1.0  # many strikes in the recent window
    counts.loc[15:29, [2017, 2020, 2023]] = (
        1.0  # spread strikes, thin in the last 3 years
    )
    return counts
