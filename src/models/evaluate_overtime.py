"""Score frozen pre-shot models on held-out OT. Run with python -m src.models.evaluate_overtime."""

import numpy as np
import pandas as pd

from src.dashboard.replay import REPLAY_FILE, SHOT_KEY
from src.utils.paths import DATA_PROCESSED, RESULTS_METRICS


DRAWS = 10_000
SEED = 20261201
SEASONS = (2022, 2023, 2024, 2025)
PREDICTIONS = {"state": "state_home_win_prob", "counts": "home_win_prob"}
METRICS = ("log_loss", "brier")


def overtime_losses(extra_columns=()):
    """Load complete keyed OT shots and compute both models’ paired event losses."""
    states = pd.read_parquet(
        DATA_PROCESSED / "game_states.parquet",
        columns=[*SHOT_KEY, "season", "period", "is_playoff_game", "target_home_win", *extra_columns],
        filters=[("season", "in", list(SEASONS)), ("period", ">=", 4)],
    )
    scores = pd.read_parquet(DATA_PROCESSED / REPLAY_FILE, columns=[*SHOT_KEY, *PREDICTIONS.values()])
    events = states.merge(scores, on=SHOT_KEY, how="left", validate="one_to_one")
    if events.isna().any().any():
        raise ValueError("Held-out OT shots must have complete identifiers, labels and predictions.")
    labels = ["season", "is_playoff_game", "target_home_win"]
    if events.groupby("game_id_unique")[labels].nunique().ne(1).any().any():
        raise ValueError("Game-level labels disagree within an overtime game.")
    if not events[["is_playoff_game", "target_home_win"]].isin([0, 1]).all().all():
        raise ValueError("Expected binary competition flags and outcomes.")
    if events.loc[events.is_playoff_game.eq(False), "period"].gt(4).any():
        raise ValueError("Unexpected regular-season shootout period in the study.")
    y = events.target_home_win.to_numpy(dtype=float)
    for model, column in PREDICTIONS.items():
        p = events[column].to_numpy(dtype=float)
        if not ((p >= 0) & (p <= 1)).all():
            raise ValueError(f"Invalid probabilities for {model}.")
        p = p.clip(1e-6, 1 - 1e-6)  # Match the chronological study's scoring convention.
        events[f"{model}_log_loss"] = -np.where(y == 1, np.log(p), np.log1p(-p))
        events[f"{model}_brier"] = (p - y) ** 2
    return events


def game_losses():
    events = overtime_losses()
    loss_columns = [f"{model}_{metric}" for model in PREDICTIONS for metric in METRICS]
    groups = events.groupby(["is_playoff_game", "season", "game_id_unique"], sort=True)
    games = groups[loss_columns].sum()
    games["shots"] = groups.size()
    return games


def draw_season(games, rng):
    """Retain whole games and use identical weights for both models and metrics."""
    shots = games["shots"].to_numpy()
    sums = games[[f"{model}_{metric}" for model in PREDICTIONS for metric in METRICS]].to_numpy()
    # Each vector contains the shot denominator, four loss totals, then four game means.
    values = np.column_stack((shots, sums, sums / shots[:, None]))
    n = len(games)
    bootstrap = np.empty((DRAWS, values.shape[1]))
    bayesian = np.empty_like(bootstrap)
    for start in range(0, DRAWS, 256):
        block = slice(start, min(start + 256, DRAWS))
        size = block.stop - start
        multiplicities = rng.multinomial(n, np.full(n, 1 / n), size=size)
        bootstrap[block] = multiplicities @ values
        # Dirichlet game weights scaled to retain the observed season mixture.
        bayesian[block] = (n * rng.dirichlet(np.ones(n), size=size)) @ values
    return n, values.sum(axis=0), bootstrap, bayesian


def summarize(seasons, samples):
    n_games = sum(samples[s][0] for s in seasons)
    point, boot, bayes = (sum(samples[s][i] for s in seasons) for i in (1, 2, 3))
    for weighting, offset in (("shot", 1), ("equal_game", 5)):
        def scores(draw):
            denominator = draw[..., :1] if weighting == "shot" else n_games
            return draw[..., offset:offset + 4] / denominator

        observed, ordinary, posterior = map(scores, (point, boot, bayes))
        for i, metric in enumerate(METRICS):
            delta = ordinary[:, i + 2] - ordinary[:, i]
            bayes_delta = posterior[:, i + 2] - posterior[:, i]
            low, high = np.quantile(delta, [0.025, 0.975])
            bayes_low, bayes_high = np.quantile(bayes_delta, [0.025, 0.975])
            yield dict(games=n_games, shots=int(point[0]), weighting=weighting, metric=metric,
                       state=observed[i], counts=observed[i + 2], delta=observed[i + 2]-observed[i],
                       ci_low=low, ci_high=high, bayes_low=bayes_low, bayes_high=bayes_high,
                       bayes_prob_counts_better=np.mean(bayes_delta < 0))


def main():
    games = game_losses()
    rows = []
    for playoff, competition in ((False, "regular_season"), (True, "playoffs")):
        subset = games.xs(playoff, level="is_playoff_game")
        samples = {
            s: draw_season(subset.xs(s, level="season"), np.random.default_rng([SEED, int(playoff), s]))
            for s in SEASONS
        }
        windows = {"all_held_out": SEASONS, "final_validation": (2022, 2023),
                   **{str(s): (s,) for s in SEASONS}}
        for name, seasons in windows.items():
            for record in summarize(seasons, samples):
                rows.append(dict(competition=competition, window=name, **record))
    report = pd.DataFrame(rows)
    report.to_csv(RESULTS_METRICS / "overtime_model_comparison.csv", index=False)
    print(report.loc[report.weighting.eq("shot")].to_string(index=False, float_format="{:.6f}".format))


if __name__ == "__main__":
    main()
