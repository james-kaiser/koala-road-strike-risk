# Koala road-strike prioritisation

If a team could inspect just 20 road segments, how much of the next two years’ reported koala road strikes would fall on those segments?

I worked on that question for NSW in 2026. This is a small, runnable extract of the ranking, evaluation and budget code from my private project. It uses a fictional road network so the example can run without wildlife locations, survey records or GIS downloads.

## Run the example

Tested on Python 3.12. From the repository root, on Linux or macOS:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
python -m unittest discover -v
```

## What the example shows

[demo.py](demo.py) generates 300 segments in 30 groups. Segments in the same group share part of their reporting rate. For each two-year period the code hides the outcomes, ranks segments from earlier counts and then checks where the next reports occurred.

| Synthetic period | Reports | All prior counts | Recent tier | Fitted model |
| --- | ---: | ---: | ---: | ---: |
| 2018–19 | 81 | 29.0% | 22.2% | 22.2% |
| 2020–21 | 75 | 32.2% | 24.3% | 24.3% |
| 2022–23 | 79 | 27.8% | 23.0% | 23.0% |
| 2024–25 | 94 | 24.0% | 22.3% | 22.3% |

The percentages are **capture@20**, the fraction of reports covered by the top 20 segments. The historical count wins all four rounds here. The generator gives each segment a stable underlying rate, so older observations remain useful. The fitted model and the recent tier give the same capture on this run. Neither result establishes which approach would work best in NSW.

## Where to look

- [Ranking](src/rank_hurdle.py) compares a simple rule (two or more reports in three years) with a one-split decision tree. The tree estimates the probability of any report. Multiplying by the mean count among positive training examples gives an expected count. Only complete two-year training windows are used.
- [Evaluation](src/validate_risk.py) handles ties without using row order. If five sites tie for two places, each contributes two fifths of its reports. The demo resamples whole groups 1,000 times, using the same sample for both rankings. The interval describes variation in their difference with predictions held fixed.
- [Allocation](src/select_actions.py) solves a separate question. Given two possible actions per site, which combination maximises assumed benefit under a budget? The integer programme can choose at most one action per site. Costs and effects are invented. The tests compare the solver with exhaustive search on a small case.

The original work involved historical records with uneven reporting and uncertain availability dates. A report count depends on observation effort. A high ranking alone says nothing about whether an intervention will prevent a collision. This example leaves out the original maps, data acquisition, field forecasts and study results.
