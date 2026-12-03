"""Partial pooling of equal-game OT loss differences within each competition.

Run with python -m src.models.hierarchical_overtime after the replay export.
The likelihood uses the game-level normal sufficient statistics for each season.
"""

import numpy as np
import pandas as pd
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
from scipy.special import logsumexp, ndtr

from src.models.evaluate_overtime import SEASONS, game_losses
from src.utils.paths import RESULTS_METRICS, RESULTS_PLOTS


# Prior SDs in native score units: competition mean, season SD, game residual SD.
PRIORS = {"log_loss": (0.05, 0.015, 0.10), "brier": (0.025, 0.0075, 0.05)}
SENSITIVITY = {"tighter": 0.5, "primary": 1.0, "wider": 2.0}


def normal_mixture_summary(weights, means, variances):
    sd = np.sqrt(variances)
    def cdf(x):
        return np.sum(weights * ndtr((x - means) / sd))
    bounds = (np.min(means - 10 * sd), np.max(means + 10 * sd))
    return dict(posterior_mean=weights @ means,
                lower_95=brentq(lambda x: cdf(x) - 0.025, *bounds),
                upper_95=brentq(lambda x: cdf(x) - 0.975, *bounds),
                prob_negative=cdf(0.0))


def fit_hierarchy(stats, prior, nodes=160):
    """Integrate both scale parameters by quadrature; integrate normal means analytically."""
    n = stats["count"].to_numpy()
    y = stats["mean"].to_numpy()
    sse = ((n - 1) * stats["var"]).sum()
    df = n.sum() - len(n)
    if np.any(n < 2) or not np.isfinite(sse) or sse <= 0:
        raise ValueError("Season groups need replicated, non-degenerate game differences.")

    mu_sd, tau_sd, sigma_sd = prior
    x, w = leggauss(nodes)
    # Integrate residual SD on a log scale centered on the within-season sample SD.
    sigma = np.sqrt(sse / df) * np.exp(1.5 * x)
    tau = 4 * tau_sd * (1 + x)
    log_weight = (np.log(w * 1.5 * sigma) - df * np.log(sigma)
                  - sse / (2 * sigma**2) - 0.5 * (sigma / sigma_sd)**2)[:, None]
    log_weight = log_weight + (np.log(w * 4 * tau_sd) - 0.5 * (tau / tau_sd)**2)
    sigma_grid, tau_grid = np.meshgrid(sigma, tau, indexing="ij")
    noise = sigma_grid.reshape(-1, 1)**2 / n
    between = tau_grid.reshape(-1, 1)**2
    variance = between + noise
    mu_var = 1 / (1 / mu_sd**2 + (1 / variance).sum(axis=1))
    mu = mu_var * (y / variance).sum(axis=1)
    log_weight = log_weight.ravel() - 0.5 * (
        np.log(variance).sum(axis=1) + np.log(mu_sd**2 / mu_var)
        + (((y - mu[:, None])**2) / variance).sum(axis=1) + (mu / mu_sd)**2
    )
    weights = np.exp(log_weight - logsumexp(log_weight))
    keep = weights > 1e-16 * weights.max()
    weights = weights[keep] / weights[keep].sum()
    mu, mu_var = mu[keep], mu_var[keep]
    pooling = (noise / variance)[keep]  # weight given to the competition mean
    means = (1 - pooling) * y + pooling * mu[:, None]
    conditional_var = pooling * between[keep]

    rows = [dict(estimate="competition_mean", **normal_mixture_summary(weights, mu, mu_var))]
    tau_mean = weights @ tau_grid.ravel()[keep]
    for i, season in enumerate(stats.index):
        var = conditional_var[:, i] + pooling[:, i]**2 * mu_var
        rows.append(dict(estimate=str(season), raw_mean=y[i], games=n[i],
                         **normal_mixture_summary(weights, means[:, i], var)))

    # Contrasts use the joint posterior, including covariance from the shared mean.
    eye = np.eye(len(n))
    contrasts = [(f"{b}_minus_{a}", eye[i + 1] - eye[i])
                 for i, (a, b) in enumerate(zip(stats.index[:-1], stats.index[1:]))]
    for label, coeff in contrasts:
        var = conditional_var @ (coeff**2) + (pooling @ coeff)**2 * mu_var
        rows.append(dict(estimate=label, raw_mean=y @ coeff,
                         **normal_mixture_summary(weights, means @ coeff, var)))
    return pd.DataFrame(rows).assign(mean_season_sd=tau_mean)


def plot_seasons(results):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.5), sharex="col", sharey=True)
    colors = {"regular_season": "#20628a", "playoffs": "#a34724"}
    for i, (competition, color) in enumerate(colors.items()):
        for j, metric in enumerate(PRIORS):
            ax = axes[i, j]
            part = results.loc[(results.competition == competition) & (results.metric == metric)
                               & (results.prior == "primary") & results.estimate.isin(map(str, SEASONS))]
            y = np.arange(len(part))[::-1]
            ax.axvline(0, color="0.55", linewidth=1)
            ax.hlines(y, part.lower_95, part.upper_95, color=color, linewidth=1.6)
            ax.scatter(part.posterior_mean, y, color=color, s=35, label="Partially pooled mean", zorder=3)
            ax.scatter(part.raw_mean, y + 0.14, facecolors="none", edgecolors="0.25",
                       s=25, label="Observed mean", zorder=3)
            ax.set_yticks(y, [f"{s}–{str(s + 1)[-2:]}" for s in SEASONS])
            ax.margins(y=0.17)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(axis="y", length=0)
            if i == 0:
                ax.set_title({"log_loss": "Log loss", "brier": "Brier score"}[metric])
            if j == 0:
                ax.set_ylabel("Regular season" if i == 0 else "Playoffs")
    fig.suptitle("Overtime loss difference per game · 95% credible intervals", fontsize=14)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.supxlabel("With prior counts minus state only   ·   Negative favors prior counts", y=0.09, fontsize=10)
    fig.tight_layout(rect=(0, 0.14, 1, 0.96))
    RESULTS_PLOTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS_PLOTS / "hierarchical_overtime.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    games = game_losses()
    fits = []
    for playoff, competition in ((False, "regular_season"), (True, "playoffs")):
        subset = games.xs(playoff, level="is_playoff_game")
        for metric, (mu_sd, tau_sd, sigma_sd) in PRIORS.items():
            differences = (subset[f"counts_{metric}"] - subset[f"state_{metric}"]) / subset.shots
            stats = differences.groupby(level="season").agg(["count", "mean", "var"]).loc[list(SEASONS)]
            for label, factor in SENSITIVITY.items():
                fit = fit_hierarchy(stats, (mu_sd, tau_sd * factor, sigma_sd))
                fits.append(fit.assign(competition=competition, metric=metric, prior=label))
    results = pd.concat(fits, ignore_index=True)
    results.to_csv(RESULTS_METRICS / "hierarchical_overtime.csv", index=False)
    plot_seasons(results)
    print(results.loc[results.prior.eq("primary")].to_string(index=False, float_format="{:.5f}".format))


if __name__ == "__main__":
    main()
