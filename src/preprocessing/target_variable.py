"""
Define target variable for win probability modeling.

Key decision:
- home_team_win_before_shootout (exclude shootout games initially)
- This is more defensible statistically and avoids contaminating the model
- Later we can build separate shootout models
"""

import pandas as pd
from src.preprocessing.ot_and_shootout_logic import is_shootout_game


def _game_group_columns(df: pd.DataFrame) -> list[str]:
    """Return columns that uniquely identify a game in the current frame."""
    if "game_id_unique" in df.columns:
        return ["game_id_unique"]
    if "season" in df.columns:
        return ["season", "game_id"]
    return ["game_id"]


def identify_game_outcomes(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each game, determine:
    1. Did home team win?
    2. Did game go to shootout?
    3. Target: home_team_win_before_shootout

    Args:
        df: Shots dataframe with game outcomes

    Returns:
        DataFrame with target variable added
    """
    # Group by game
    game_cols = _game_group_columns(df)
    outcomes = df.assign(_is_shootout=is_shootout_game(df))
    game_outcomes = (
        outcomes.groupby(game_cols)
        .agg(
            {
                "home_team_won": "first",  # Should be same for all rows in game
                "period": "max",
                "is_playoff_game": "first",
                "_is_shootout": "max",
            }
        )
        .reset_index()
    )

    game_outcomes["went_to_shootout"] = game_outcomes.pop("_is_shootout").astype(bool)

    # Target: home team won
    # (We filter out shootout games separately)
    game_outcomes["home_team_win_before_shootout"] = game_outcomes["home_team_won"].astype(
        bool
    )

    return game_outcomes


def add_target_to_shots(
    df: pd.DataFrame,
    exclude_shootouts: bool = True,
) -> pd.DataFrame:
    """
    Add target variable to shot-level data.

    Args:
        df: Shots dataframe
        exclude_shootouts: If True, remove shootout games before returning

    Returns:
        DataFrame with target variable; optionally filtered
    """
    # Ensure target exists
    if "home_team_won" not in df.columns:
        raise ValueError("home_team_won not found in dataframe")

    # Add target (same for all rows in a game)
    game_cols = _game_group_columns(df)
    df["target_home_win"] = df.groupby(game_cols)["home_team_won"].transform("first")

    if exclude_shootouts:
        # Identify and remove shootout games
        is_shootout = is_shootout_game(df)
        games_removed = is_shootout.groupby(
            [df[col] for col in game_cols], sort=False
        ).first().sum()

        rows_before = len(df)
        df = df[~is_shootout].copy()
        rows_after = len(df)

        print(f"Excluded {games_removed:.0f} shootout games: {rows_before - rows_after:,} rows")

    return df
