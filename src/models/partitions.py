"""Chronological partitions for the NHL modelling study."""

import pandas as pd


def make_partition_masks(data: pd.DataFrame) -> dict[str, pd.Series]:
    """Validate partition inputs and return season-based Boolean masks."""
    required_columns = {"season", "game_id_unique"}
    missing_columns = required_columns - set(data.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )
    if data.empty:
        raise ValueError("Partition input must contain at least one row.")

    missing_seasons = data["season"].isna()
    if missing_seasons.any():
        raise ValueError(
            f"Season is missing in {int(missing_seasons.sum())} rows."
        )

    missing_game_ids = data["game_id_unique"].isna()
    if missing_game_ids.any():
        raise ValueError(
            f"Game identifier is missing in {int(missing_game_ids.sum())} rows."
        )
    seasons = data["season"]

    if (
        not pd.api.types.is_numeric_dtype(seasons)
        or pd.api.types.is_bool_dtype(seasons)
    ):
        raise ValueError("Season values must be numeric, not strings or booleans.")

    integer_valued = seasons.mod(1).eq(0)
    if not integer_valued.all():
        raise ValueError("Season values must be finite whole numbers.")

    allowed_seasons = range(2014, 2026)
    valid_seasons = seasons.isin(allowed_seasons)

    if not valid_seasons.all():
        unexpected = sorted(seasons.loc[~valid_seasons].unique().tolist())
        raise ValueError(
            f"Season values must be within 2014–2025; found: {unexpected}"
        )
    seasons_per_game = (
        data.groupby("game_id_unique", observed=True)["season"].nunique()
    )
    conflicting_games = seasons_per_game.loc[seasons_per_game > 1]

    if not conflicting_games.empty:
        examples = conflicting_games.index[:5].tolist()
        raise ValueError(
            "Each game identifier must belong to exactly one season. "
            f"Found {len(conflicting_games)} conflicting identifiers; "
            f"examples: {examples}"
        )
    masks = {
        "initial_fit": seasons.between(2014, 2017),
        "tuning": seasons.between(2018, 2019),
        "refit": seasons.between(2014, 2019),
        "calibration": seasons.between(2020, 2021),
        "final_validation": seasons.between(2022, 2023),
        "transfer_2024": seasons.eq(2024),
        "transfer_2025": seasons.eq(2025),
    }
    empty_partitions = [
        name
        for name, mask in masks.items()
        if not mask.any()
    ]

    if empty_partitions:
        raise ValueError(
            f"Required partitions contain no rows: {empty_partitions}"
        )
    base_partition_names = [
        "initial_fit",
        "tuning",
        "calibration",
        "final_validation",
        "transfer_2024",
        "transfer_2025",
    ]

    membership_count = sum(
        masks[name].astype("int8")
        for name in base_partition_names
    )

    if not membership_count.eq(1).all():
        raise ValueError(
            "Every row must belong to exactly one base partition."
        )

    expected_refit = masks["initial_fit"] | masks["tuning"]
    if not masks["refit"].equals(expected_refit):
        raise ValueError(
            "Refit must equal the union of initial fitting and tuning."
        )

    return masks