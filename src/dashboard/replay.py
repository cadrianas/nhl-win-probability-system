"""Shot-keyed replay of the chronological XGBoost study."""

import pandas as pd


SHOT_KEY = ["game_id_unique", "shot_id"]
REPLAY_FILE = "xgboost_shot_count_replay.parquet"
FEATURE_SET = "state_plus_shot_counts"
CONTRIBUTION_PREFIX = "shap__"


def difference_pp(with_counts, state_only):
    """Signed change in home win probability, measured in percentage points."""
    return 100 * (with_counts.astype("float64") - state_only.astype("float64"))


def match_predictions(states: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Keep every state in replay order. Ambiguous and unscored shots get a gap."""
    required = [*SHOT_KEY, "home_win_prob"]
    for frame, columns in ((states, SHOT_KEY), (predictions, required)):
        missing = set(columns).difference(frame.columns)
        if missing:
            raise ValueError(f"Missing replay columns: {', '.join(sorted(missing))}")

    contributions = [c for c in predictions if c.startswith(CONTRIBUTION_PREFIX)]
    # Older keyed exports contain only the shot-count model.
    probabilities = ["home_win_prob", "state_home_win_prob"]
    scores = predictions.reindex(columns=SHOT_KEY + probabilities + contributions)
    valid_keys = scores[SHOT_KEY].notna().all(axis=1) & ~scores.duplicated(SHOT_KEY, keep=False)
    replay = states.merge(scores.loc[valid_keys], on=SHOT_KEY, how="left", validate="many_to_one")
    unique_shot = ~replay.duplicated(SHOT_KEY, keep=False)
    for column in probabilities:
        probability = pd.to_numeric(replay[column], errors="coerce")
        replay[column] = probability.where(unique_shot & probability.between(0, 1))
    replay.loc[replay["home_win_prob"].isna(), contributions] = float("nan")
    replay["difference_pp"] = difference_pp(replay["home_win_prob"], replay["state_home_win_prob"])
    return replay


def export_study_replay(states, features, model, platt, study_predictions, path):
    """Export both held-out estimates and the shot-count model’s tree contributions.

    Verify the serialized replay against the notebook predictions separately for
    regular-season and playoff shots before replacing the previous export.
    """
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import numpy as np
    from scipy.special import logit
    from xgboost import DMatrix

    # Both series come from the same chronological run, keyed at inference time.
    reference = study_predictions.loc[
        study_predictions["feature_set"].isin(["state", FEATURE_SET])
    ].pivot(index=SHOT_KEY, columns="feature_set", values="probability_platt")
    reference = reference.reindex(columns=["state", FEATURE_SET]).rename(columns={
        "state": "expected_state", FEATURE_SET: "expected_counts",
    })
    expected = states[[*SHOT_KEY, "is_playoff_game"]].merge(
        reference, on=SHOT_KEY, how="outer", validate="one_to_one", indicator=True
    )
    if (not expected["_merge"].eq("both").all() or expected[SHOT_KEY].isna().any().any()
            or not expected["is_playoff_game"].isin([True, False]).all()
            or not expected["expected_counts"].between(0, 1).all()
            or not expected["expected_state"].between(0, 1).all()):
        raise ValueError("Both study models must cover the same valid held-out shots.")

    preprocessor = model.named_steps["preprocess"]
    booster = model.named_steps["model"].get_booster()
    names = [CONTRIBUTION_PREFIX + name for name in preprocessor.get_feature_names_out()]
    batches = []
    for start in range(0, len(states), 25000):
        batch = states.iloc[start:start + 25000]
        inputs = batch[features]
        raw = model.predict_proba(inputs)[:, 1]
        odds = logit(np.clip(raw, 1e-6, 1 - 1e-6)).reshape(-1, 1)
        scores = batch[SHOT_KEY].reset_index(drop=True).copy()
        scores["home_win_prob"] = platt.predict_proba(odds)[:, 1]
        matrix = DMatrix(preprocessor.transform(inputs), nthread=4)
        # XGBoost's final contribution is the intercept, not a feature.
        contributions = booster.predict(matrix, pred_contribs=True)[:, :-1]
        batches.append(pd.concat([scores, pd.DataFrame(contributions, columns=names)], axis=1))

    paired = pd.concat(batches, ignore_index=True).merge(
        reference["expected_state"].rename("state_home_win_prob"), on=SHOT_KEY, validate="one_to_one"
    )
    paired["difference_pp"] = difference_pp(paired["home_win_prob"], paired["state_home_win_prob"])
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        paired.to_parquet(staged, index=False)
        stored = pd.read_parquet(staged, columns=[*SHOT_KEY, "home_win_prob", "state_home_win_prob", "difference_pp"])
        np.testing.assert_array_equal(
            stored["difference_pp"], difference_pp(stored["home_win_prob"], stored["state_home_win_prob"])
        )
        replay = match_predictions(expected, stored)
        summary = []
        for playoff, label in ((False, "Regular season"), (True, "Playoffs")):
            part = replay.loc[replay["is_playoff_game"].eq(playoff)]
            if part.empty:
                raise ValueError(f"No held-out shots for {label}.")
            counts_error = (part["home_win_prob"] - part["expected_counts"]).abs()
            state_error = (part["state_home_win_prob"] - part["expected_state"]).abs()
            if not (counts_error.le(1e-7) & state_error.le(1e-7)).all():
                raise ValueError(f"{label} replay disagrees with the chronological model.")
            summary.append({"competition": label, "games": part["game_id_unique"].nunique(),
                            "shots": len(part), "max_probability_difference": max(counts_error.max(), state_error.max())})
        staged.replace(path)
    return pd.DataFrame(summary)
