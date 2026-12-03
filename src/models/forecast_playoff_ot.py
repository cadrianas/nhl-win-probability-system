"""Reproduce the 2026–27 locked playoff forecast on stdout."""

import pandas as pd

from src.models.hierarchical_playoff_series import (
    LOCKED_HALF_LIFE, LOCKED_RULE, METRICS, MIN_WEIGHTED_SEASONS,
    fit_nested, playoff_games, series_layouts,
)


def forecast(training, target_season, nodes=48):
    years = sorted(training.season.unique())
    if not years or years[-1] >= target_season:
        raise ValueError("The forecast needs completed seasons preceding its target.")
    layouts = series_layouts(training)
    rows = []
    for metric in METRICS:
        probability = 0.5
        if len(years) >= MIN_WEIGHTED_SEASONS:
            fit = fit_nested(training, metric, nodes=nodes, future_layouts=layouts,
                             half_life=LOCKED_HALF_LIFE)
            probability = fit.set_index("window").loc["new_season_observed", "prob_negative"]
        rows.append(dict(target_season=target_season, rule=LOCKED_RULE, fit_seasons=",".join(map(str, years)),
                         games=len(training), series=sum(map(len, layouts)), metric=metric,
                         prob_improved=probability, baseline=0.5, difference_pp=100 * (probability - 0.5)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    seasons = (2022, 2023, 2024, 2025)
    training = playoff_games(seasons)
    if tuple(sorted(training.season.unique())) != seasons:
        raise ValueError("Reproduction requires all four locked training seasons.")
    print(forecast(training, 2026).assign(locked_on="2026-12-03").to_csv(index=False), end="")
