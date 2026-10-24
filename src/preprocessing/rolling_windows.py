"""
Compute rolling-window statistics within a game.

Examples:
- Shots last 2 minutes
- xG last 5 minutes
- Momentum indicators

These features capture recent team performance and pressure.
"""

import pandas as pd
import numpy as np


def _ordered_game(game_group: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Order game events consistently, including events sharing a timestamp."""
    time_col = "game_seconds_elapsed" if "game_seconds_elapsed" in game_group else "time_elapsed"
    order_cols = [time_col]
    for col in ("event_id", "shot_id"):
        if col in game_group.columns:
            order_cols.append(col)
    return game_group.sort_values(order_cols, kind="mergesort"), time_col


def calculate_rolling_shots(
    game_group: pd.DataFrame,
    window_seconds: int,
) -> pd.DataFrame:
    """
    For each row, count shots in the preceding window_seconds.

    Args:
        game_group: DataFrame of all shots in one game, sorted by game_seconds_elapsed
        window_seconds: e.g., 120 (2 min) or 300 (5 min)

    Returns:
        Same group with new columns 'shots_home' and 'shots_away' for the window
    """
    ordered, time_col = _ordered_game(game_group)
    times = ordered[time_col].to_numpy()
    teams = ordered["team"].to_numpy()
    ends = np.arange(len(ordered))  # End is exclusive: current shot is omitted.
    starts = np.searchsorted(times, times - window_seconds, side="left")
    home_prefix = np.r_[0, np.cumsum(teams == "HOME")]
    away_prefix = np.r_[0, np.cumsum(teams == "AWAY")]
    home_counts = home_prefix[ends] - home_prefix[starts]
    away_counts = away_prefix[ends] - away_prefix[starts]

    return pd.DataFrame(
        {"shots_home": home_counts, "shots_away": away_counts}, index=ordered.index
    )


def add_rolling_windows(game_group: pd.DataFrame) -> pd.DataFrame:
    """
    Add 2-minute and 5-minute rolling shot counts.

    Args:
        game_group: All shots in one game, sorted by game_seconds_elapsed

    Returns:
        game_group with new columns:
        - shots_last_2min_home, shots_last_2min_away
        - shots_last_5min_home, shots_last_5min_away
    """
    rolling_2min = calculate_rolling_shots(game_group, window_seconds=120)
    rolling_5min = calculate_rolling_shots(game_group, window_seconds=300)

    game_group["shots_last_2min_home"] = rolling_2min["shots_home"]
    game_group["shots_last_2min_away"] = rolling_2min["shots_away"]
    game_group["shots_last_5min_home"] = rolling_5min["shots_home"]
    game_group["shots_last_5min_away"] = rolling_5min["shots_away"]

    return game_group


def calculate_rolling_xg(
    game_group: pd.DataFrame,
    window_seconds: int,
) -> pd.DataFrame:
    """
    For each row, sum xG in the preceding window_seconds.

    Args:
        game_group: DataFrame of all shots in one game
        window_seconds: e.g., 120 (2 min) or 300 (5 min)

    Returns:
        DataFrame with columns 'xg_home' and 'xg_away'
    """
    ordered, time_col = _ordered_game(game_group)
    times = ordered[time_col].to_numpy()
    teams = ordered["team"].to_numpy()
    xg = ordered["x_goal"].to_numpy()
    ends = np.arange(len(ordered))
    starts = np.searchsorted(times, times - window_seconds, side="left")
    home_prefix = np.r_[0.0, np.cumsum(np.where(teams == "HOME", xg, 0.0))]
    away_prefix = np.r_[0.0, np.cumsum(np.where(teams == "AWAY", xg, 0.0))]
    home_xg = home_prefix[ends] - home_prefix[starts]
    away_xg = away_prefix[ends] - away_prefix[starts]

    return pd.DataFrame({"xg_home": home_xg, "xg_away": away_xg}, index=ordered.index)
