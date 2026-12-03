"""Decompose the playoff OT shift under equal game weights and measure game influence."""

import numpy as np
import pandas as pd

from src.models.evaluate_overtime import METRICS, SEASONS, overtime_losses
from src.models.hierarchical_overtime import PRIORS, fit_hierarchy
from src.utils.paths import RESULTS_METRICS


def shot_data():
    events = overtime_losses(("cumulative_home_shots", "cumulative_away_shots",
                              "home_team_code", "away_team_code"))
    events = events.loc[events.is_playoff_game.eq(True)].copy()
    differential = events.cumulative_home_shots - events.cumulative_away_shots
    events["band"] = pd.cut(differential, [-np.inf, -15, -5, 4, 14, np.inf],
                            labels=["<=-15", "-14:-5", "-4:+4", "+5:+14", ">=+15"])
    events["ot"] = events.period - 3
    events["weight"] = 1 / events.groupby("game_id_unique").shot_id.transform("size")
    for metric in METRICS:
        events[metric] = events[f"counts_{metric}"] - events[f"state_{metric}"]
    for column in (*METRICS, "home_win_prob", "state_home_win_prob", "target_home_win"):
        events["weighted_" + column] = events.weight * events[column]
    return events


def breakdown(events, label):
    n_games = events.game_id_unique.nunique()
    summaries = []
    for columns in (["ot"], ["band"], ["ot", "band"]):
        grouped = events.groupby(columns, observed=True)
        table = grouped.agg(games=("game_id_unique", "nunique"), shots=("shot_id", "size"),
                            game_mass=("weight", "sum"))
        # A game can visit several bins. Count its outcome once in every bin it visits.
        game_visits = events.drop_duplicates([*columns, "game_id_unique"])
        table["home_wins"] = game_visits.groupby(columns, observed=True).target_home_win.sum()
        table["weight_share"] = table.game_mass / n_games
        for metric in METRICS:
            loss = grouped["weighted_" + metric].sum()
            table[metric] = loss / table.game_mass
            table["contribution_" + metric] = loss / n_games
        for column in ("home_win_prob", "state_home_win_prob", "target_home_win"):
            table[column] = grouped["weighted_" + column].sum() / table.game_mass
        table = table.drop(columns="game_mass").reset_index()
        summaries.append(table.assign(window=label, breakdown="_and_".join(columns)))
    return pd.concat(summaries, ignore_index=True)


def game_influence(games):
    """Raw season averages and later-minus-first contrast after deleting each game."""
    early = games.season.eq(SEASONS[0])
    result = games.copy()
    for metric in METRICS:
        values = games[metric]
        result["season_without_" + metric] = (
            values.groupby(games.season).transform("sum") - values
        ) / (values.groupby(games.season).transform("size") - 1)
        mean = values.groupby(early).transform("mean")
        n = values.groupby(early).transform("size")
        delta = values[~early].mean() - values[early].mean()
        result["contrast_without_" + metric] = delta + np.where(early, 1, -1) * (values - mean) / (n - 1)
        # Refit the previous primary Bayesian adjacent-season contrast after each deletion.
        posterior = []
        for game_id in games.game_id_unique:
            retained = games.loc[games.game_id_unique.ne(game_id)]
            stats = retained.groupby("season")[metric].agg(["count", "mean", "var"])
            fit = fit_hierarchy(stats, PRIORS[metric], nodes=96).set_index("estimate")
            posterior.append(fit.loc["2023_minus_2022", "prob_negative"])
        result["prob_2023_better_than_2022_without_" + metric] = posterior
    return result


def deletion_bounds(games):
    """Extrema over every allocation of k deletions across the two groups."""
    early = games.season.eq(SEASONS[0])
    rows = []
    for metric in METRICS:
        first = np.sort(games.loc[early, metric])
        later = np.sort(games.loc[~early, metric])
        for k in range(4):
            minima, maxima = [], []
            for ne in range(k + 1):
                nl = k - ne
                minima.append(later[:len(later)-nl].mean() - first[ne:].mean())
                maxima.append(later[nl:].mean() - first[:len(first)-ne].mean())
            rows.append(dict(metric=metric, games_removed=k,
                             min_later_minus_first=min(minima), max_later_minus_first=max(maxima)))
    return pd.DataFrame(rows)


def with_matchups(games):
    """Make series labels independent of which club played at home."""
    clubs = np.sort(games[["away", "home"]].to_numpy(dtype=str), axis=1)
    return games.assign(team_a=clubs[:, 0], team_b=clubs[:, 1])


def series_influence(games):
    """Omit one season-specific matchup, preserving equal weight per retained OT game."""
    matchups = with_matchups(games)
    early = games.season.eq(SEASONS[0])
    metrics = list(METRICS)
    baseline = games.loc[~early, metrics].mean() - games.loc[early, metrics].mean()
    rows = []
    for (season, a, b), omitted in matchups.groupby(["season", "team_a", "team_b"]):
        keep = ~games.game_id_unique.isin(omitted.game_id_unique)
        first = games.loc[keep & early, metrics]
        later = games.loc[keep & ~early, metrics]
        row = dict(season=season, team_a=a, team_b=b, ot_games_omitted=len(omitted),
                   first_games_retained=len(first), later_games_retained=len(later))
        for metric in metrics:
            row[f"first_{metric}"] = first[metric].mean()
            row[f"later_{metric}"] = later[metric].mean()
            contrast = row[f"later_{metric}"] - row[f"first_{metric}"]
            row[f"contrast_without_{metric}"] = contrast
            row[f"change_from_full_{metric}"] = contrast - baseline[metric]
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_seasons(games, cluster):
    """Yield paired loss sums and game counts for whole-cluster draws in each season."""
    random = np.random.default_rng(20261202)
    replicates = 10000
    for season, subset in games.groupby("season", sort=True):
        groups = subset.groupby(cluster, sort=True)
        losses = groups[list(METRICS)].sum().to_numpy()
        sizes = groups.size().to_numpy()
        indices = random.integers(len(sizes), size=(replicates, len(sizes)))
        draws = losses[indices].sum(axis=1)
        game_counts = sizes[indices].sum(axis=1)
        yield season, draws, game_counts[:, None]


def bootstrap_contrast(games, cluster):
    samples = {season: (loss, size) for season, loss, size in bootstrap_seasons(games, cluster)}
    first_loss, first_size = samples[SEASONS[0]]
    later_loss, later_size = zip(*(samples[s] for s in SEASONS[1:]))
    return sum(later_loss) / sum(later_size) - first_loss / first_size


def later_series_intervals(games):
    """Compare frozen models directly in later playoffs, weighting each OT game equally."""
    later = with_matchups(games.loc[games.season.isin(SEASONS[1:])])
    cluster = ["team_a", "team_b"]
    rows = []

    def summarize(window, group, losses, sizes):
        means = group[list(METRICS)].mean()
        bounds = np.quantile(losses / sizes, [0.025, 0.975], axis=0)
        n_series = len(group.drop_duplicates(["season", *cluster]))
        for i, metric in enumerate(METRICS):
            rows.append(dict(window=window, games=len(group), series=n_series, metric=metric,
                             counts_minus_state=means[metric], ci_low=bounds[0, i], ci_high=bounds[1, i]))

    samples = list(bootstrap_seasons(later, cluster))
    for season, loss, size in samples:
        summarize(str(season), later.loc[later.season.eq(season)], loss, size)
    summarize("pooled", later, sum(loss for _, loss, _ in samples), sum(size for _, _, size in samples))
    return pd.DataFrame(rows)


def season_contrast(games, subgroups):
    """Compare game and series percentile intervals for the same equal-game contrast."""
    draws = bootstrap_contrast(games, ["game_id_unique"])
    series_draws = bootstrap_contrast(with_matchups(games), ["team_a", "team_b"])
    early_games = games.season.eq(SEASONS[0])
    summary = []
    for i, metric in enumerate(METRICS):
        early_mean = games.loc[early_games, metric].mean()
        later_mean = games.loc[~early_games, metric].mean()
        bands = subgroups.loc[subgroups.breakdown.eq("band")].set_index(["window", "band"])
        standardized = (bands.loc["2022", "weight_share"] * bands.loc["later", metric]).sum(min_count=5)
        low, high = np.quantile(draws[:, i], [0.025, 0.975])
        series_low, series_high = np.quantile(series_draws[:, i], [0.025, 0.975])
        summary.append(dict(metric=metric, first=early_mean, later=later_mean,
                            later_minus_first=later_mean - early_mean, ci_low=low, ci_high=high,
                            series_ci_low=series_low, series_ci_high=series_high,
                            later_at_first_band_mix=standardized))
    return pd.DataFrame(summary)


def main():
    events = shot_data()
    games = events.groupby(["season", "game_id_unique"]).agg(
        away=("away_team_code", "first"), home=("home_team_code", "first"),
        home_won=("target_home_win", "first"), shots=("shot_id", "size"), max_ot=("ot", "max"),
        log_loss=("log_loss", "mean"), brier=("brier", "mean"),
    ).reset_index()
    panels = [breakdown(group, str(year)) for year, group in events.groupby("season")]
    panels.append(breakdown(events.loc[events.season.gt(SEASONS[0])], "later"))
    report = pd.concat(panels, ignore_index=True)
    for (window, _), group in report.groupby(["window", "breakdown"]):
        subset = games[games.season.gt(SEASONS[0])] if window == "later" else games[games.season.eq(int(window))]
        for metric in METRICS:
            np.testing.assert_allclose(group["contribution_" + metric].sum(), subset[metric].mean())
    influence = game_influence(games)
    bounds = deletion_bounds(games)
    contrast = season_contrast(games, report)
    for name, table in (("subgroups", report), ("games", influence), ("deletions", bounds),
                        ("season_contrast", contrast), ("series", series_influence(games)),
                        ("later_series_bootstrap", later_series_intervals(games))):
        table.to_csv(RESULTS_METRICS / f"playoff_ot_{name}.csv", index=False)


if __name__ == "__main__":
    main()
