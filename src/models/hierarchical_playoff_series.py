"""Estimate historical and new playoff OT season means with series nested within seasons."""

import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss
from scipy.special import logsumexp

from src.models.diagnose_playoff_overtime import shot_data, with_matchups
from src.models.evaluate_overtime import METRICS, SEASONS
from src.models.hierarchical_overtime import PRIORS, SENSITIVITY, normal_mixture_summary
from src.utils.paths import RESULTS_METRICS


LOCKED_RULE = "50_50_then_half_season"
LOCKED_HALF_LIFE = 0.5
MIN_WEIGHTED_SEASONS = 2


def playoff_games(seasons=SEASONS):
    events = shot_data()
    games = events.loc[events.season.isin(seasons)].groupby(["season", "game_id_unique"]).agg(
        away=("away_team_code", "first"), home=("home_team_code", "first"),
        log_loss=("log_loss", "mean"), brier=("brier", "mean"),
    ).reset_index()
    return with_matchups(games)


def later_games():
    return playoff_games(SEASONS[1:])


def half_normal_grid(scale, nodes):
    # Squaring the coordinate gives finer resolution near zero. Integrate to 8 prior SDs.
    x, w = leggauss(nodes)
    sd = 2 * scale * (1 + x)**2
    log_mass = np.log(4 * scale * (1 + x) * w) - 0.5 * (sd / scale)**2
    return sd, log_mass


def fit_nested(games, metric, factor=1.0, nodes=48, future_layouts=None, half_life=None):
    """Integrate Gaussian series and season effects analytically and SDs by quadrature."""
    mu_sd, group_sd, residual_sd = PRIORS[metric]
    # The within-series residual likelihood is narrower than either group-scale likelihood.
    game_sd, game_mass = half_normal_grid(residual_sd, 3 * nodes)
    series_sd, series_mass = half_normal_grid(group_sd * factor, nodes)
    season_sd, season_mass = half_normal_grid(group_sd * factor, nodes)
    log_weight = game_mass[:, None] + series_mass
    means, variances, game_counts, series_counts = [], [], [], []
    seasons, powers = [], []
    latest = games.season.max()
    for season, subset in games.groupby("season", sort=True):
        power = 1.0 if half_life is None else 0.5**((latest - season) / half_life)
        powers.append(power)
        series = subset.groupby(["team_a", "team_b"])[metric]
        n = series.size().to_numpy()
        y = series.mean().to_numpy()
        within_sse = ((subset[metric] - series.transform("mean"))**2).sum()
        residual_df = len(subset) - len(n)
        log_weight -= power * (residual_df * np.log(game_sd) + within_sse / (2 * game_sd**2))[:, None]

        # Each series mean observes the season mean with both series and game variation.
        v = series_sd[None, :, None]**2 + game_sd[:, None, None]**2 / n
        variance = 1 / (1 / v).sum(axis=-1)
        mean = variance * (y / v).sum(axis=-1)
        log_weight -= 0.5 * power * ((np.log(v) + (y - mean[..., None])**2 / v).sum(axis=-1)
                             - np.log(variance))
        means.append(mean)
        variances.append(variance)
        seasons.append(season)
        game_counts.append(len(subset))
        series_counts.append(len(n))

    # Axes are game SD, series SD, season SD and season label, respectively.
    y = np.stack(means, axis=-1)[:, :, None, :]
    noise = np.stack(variances, axis=-1)[:, :, None, :]
    between = season_sd[None, None, :, None]**2
    v = noise + between
    # Discount each season's marginal likelihood after integrating its series and season effects.
    powers = np.asarray(powers)
    mu_var = 1 / (1 / mu_sd**2 + (powers / v).sum(axis=-1))
    mu = mu_var * (powers * y / v).sum(axis=-1)
    log_weight = log_weight[..., None] + season_mass - 0.5 * (
        (powers * (np.log(v) + (y - mu[..., None])**2 / v)).sum(axis=-1)
        + np.log(mu_sd**2 / mu_var) + (mu / mu_sd)**2
    )
    weights = np.exp(log_weight - logsumexp(log_weight))
    keep = weights > weights.max() * 1e-16
    weights = weights[keep] / weights[keep].sum()
    shrink = noise / v
    conditional_var = (shrink * between)[keep]
    season_means = ((1 - shrink) * y + shrink * mu[..., None])[keep]
    shrink = shrink[keep]
    mu_var = mu_var[keep]

    # The pooled target is a weighted mean of these seasons, with their posterior covariance.
    coefficients = np.vstack([np.eye(len(seasons)), np.array(game_counts) / sum(game_counts)])
    rows = []
    for label, coeff, n, k in zip([*map(str, seasons), "pooled"], coefficients,
                                  [*game_counts, sum(game_counts)], [*series_counts, sum(series_counts)]):
        variance = conditional_var @ (coeff**2) + (shrink @ coeff)**2 * mu_var
        summary = normal_mixture_summary(weights, season_means @ coeff, variance)
        rows.append(dict(window=label, metric=metric, games=n, series=k, **summary))

    if future_layouts is not None:
        # A fresh season effect is independent of historical season effects given the hyperparameters.
        center = mu[keep]
        season_variance = mu_var + np.broadcast_to(season_sd**2, keep.shape)[keep]
        season_summary = normal_mixture_summary(weights, center, season_variance)
        game_variance = np.broadcast_to(game_sd[:, None, None]**2, keep.shape)[keep]
        series_variance = np.broadcast_to(series_sd[None, :, None]**2, keep.shape)[keep]
        # In a realized equal-game mean, a series with n OT games has weight n / total games.
        realized_variances = [
            season_variance + game_variance / sizes.sum() + series_variance * ((sizes / sizes.sum())**2).sum()
            for sizes in future_layouts
        ]
        layouts = len(realized_variances)
        realized_summary = normal_mixture_summary(np.tile(weights / layouts, layouts),
                                                  np.tile(center, layouts), np.concatenate(realized_variances))
        for label, summary in (("new_season_mean", season_summary), ("new_season_observed", realized_summary)):
            rows.append(dict(window=label, metric=metric, games=sum(game_counts),
                             series=sum(series_counts), **summary))
    return pd.DataFrame(rows)


def series_layouts(games):
    sizes = games.groupby(["season", "team_a", "team_b"]).size()
    return [group.to_numpy() for _, group in sizes.groupby(level="season")]


def score_held_out_season(training, season, held_out, nodes, half_life=None):
    """Score realized-season forecasts with layout uncertainty estimated from training games."""
    layouts = series_layouts(training)
    for metric in METRICS:
        fit = fit_nested(training, metric, nodes=nodes, future_layouts=layouts, half_life=half_life).set_index("window")
        prediction = fit.loc["new_season_observed"]
        actual = held_out[metric].mean()
        improved = actual < 0
        p = prediction.prob_negative
        yield dict(held_out_season=season, metric=metric, fit_games=len(training),
                   fit_series=sum(map(len, layouts)), held_out_games=len(held_out),
                   held_out_series=held_out.groupby(["team_a", "team_b"]).ngroups,
                   prob_improved=p, predicted_mean=prediction.posterior_mean,
                   lower_95=prediction.lower_95, upper_95=prediction.upper_95,
                   actual_difference=actual, improved=improved,
                   direction_correct=(p > 0.5) == improved,
                   inside_95=prediction.lower_95 <= actual <= prediction.upper_95,
                   direction_brier=(p - float(improved))**2,
                   direction_log_loss=-np.log(p) if improved else -np.log1p(-p))


def leave_one_season_out(games, nodes=48):
    """Forecast each realized equal-game mean using only the other seasons' games and layouts."""
    rows = []
    for season, held_out in games.groupby("season", sort=True):
        training = games.loc[games.season.ne(season)]
        rows.extend(score_held_out_season(training, season, held_out, nodes))
    return pd.DataFrame(rows)


def chronological_forecasts(games, nodes=48, half_life=None):
    """Start with one season of history and expand the training set after each forecast."""
    rows = []
    for season in sorted(games.season.unique())[1:]:
        training = games.loc[games.season.lt(season)]
        held_out = games.loc[games.season.eq(season)]
        history = ",".join(map(str, sorted(training.season.unique())))
        for row in score_held_out_season(training, season, held_out, nodes, half_life):
            rows.append(dict(fit_seasons=history, **row))
    return pd.DataFrame(rows)


def compare_recency(games, current):
    columns = ["fit_seasons", "held_out_season", "metric", "actual_difference", "improved",
               "prob_improved", "direction_brier", "direction_log_loss"]
    comparisons = [current[columns].assign(forecast="current")]
    even = current[columns].assign(prob_improved=0.5, direction_brier=0.25, direction_log_loss=np.log(2))
    history_sizes = current.held_out_season.map(
        {season: n for n, season in enumerate(sorted(games.season.unique()))}
    )
    for half_life, label in ((0.5, "half_season_half_life"), (1.0, "one_season_half_life"),
                             (2.0, "two_season_half_life")):
        recent = chronological_forecasts(games, half_life=half_life)
        comparisons.append(recent[columns].assign(forecast=label))
        if half_life == LOCKED_HALF_LIFE:
            later_seasons = current.loc[history_sizes.ge(MIN_WEIGHTED_SEASONS), "held_out_season"]
            rule = pd.concat([even.loc[history_sizes.lt(MIN_WEIGHTED_SEASONS)],
                              recent.loc[recent.held_out_season.isin(later_seasons), columns]])
            comparisons.append(rule.assign(forecast=LOCKED_RULE))
    comparisons.append(even.assign(forecast="50_50"))
    return pd.concat(comparisons, ignore_index=True)


def main():
    games = playoff_games()
    layouts = series_layouts(games)
    fits = []
    for history, subset in (("all_four", games), ("later_three", games.loc[games.season.isin(SEASONS[1:])])):
        for metric in METRICS:
            for label, factor in SENSITIVITY.items():
                fit = fit_nested(subset, metric, factor, future_layouts=layouts)
                fits.append(fit.assign(prior=label, fit_history=history))
    result = pd.concat(fits, ignore_index=True)
    future = result.window.str.startswith("new_season")
    historical = result.loc[~future & result.fit_history.eq("later_three")].drop(columns="fit_history")
    historical.to_csv(RESULTS_METRICS / "later_playoff_ot_hierarchical_series.csv", index=False)
    forecast = result.loc[future].rename(columns={"window": "target", "games": "fit_games", "series": "fit_series"})
    forecast.to_csv(RESULTS_METRICS / "new_playoff_ot_season_predictions.csv", index=False)
    held_out = leave_one_season_out(games)
    held_out.to_csv(RESULTS_METRICS / "playoff_ot_leave_one_season_out.csv", index=False)
    current = chronological_forecasts(games)
    current.to_csv(RESULTS_METRICS / "playoff_ot_chronological_forecasts.csv", index=False)
    compare_recency(games, current).to_csv(RESULTS_METRICS / "playoff_ot_recency_comparison.csv", index=False)
    print(forecast.loc[forecast.prior.eq("primary")].to_string(index=False))


if __name__ == "__main__":
    main()
