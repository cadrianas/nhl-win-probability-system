"""Historical shot-by-shot NHL win probability replay."""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pyarrow import ArrowException

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.dashboard.replay import CONTRIBUTION_PREFIX, REPLAY_FILE, SHOT_KEY, match_predictions
from src.utils.paths import DATA_PROCESSED, RESULTS_METRICS

st.set_page_config(page_title="NHL Win Probability", page_icon="🏒", layout="wide")
HOME_COLOR = "#1f77b4"
AWAY_COLOR = "#d62728"


@st.cache_data(show_spinner=False)
def game_catalog(path, modified):
    columns = ["season", "is_playoff_game", "game_id_unique", "away_team_code", "home_team_code"]
    return pd.read_parquet(path, columns=columns).drop_duplicates()


@st.cache_data(show_spinner=False, max_entries=16)
def read_game(path, modified, game_id, columns=None):
    return pd.read_parquet(path, filters=[("game_id_unique", "=", int(game_id))], columns=columns)


def probability_label(value):
    return "Unavailable" if pd.isna(value) else f"{value:.2%}"


def difference_label(value):
    return "Unavailable" if pd.isna(value) else f"{value:+.2f} pp"


def show_playoff_forecast():
    with st.container(border=True):
        st.subheader("2026–27 playoff overtime forecast")
        try:
            forecast = pd.read_csv(RESULTS_METRICS / "playoff_ot_2026_27_locked_forecast.csv")
            rows = forecast.set_index("metric", verify_integrity=True).loc[["log_loss", "brier"]]
            rows["prob_improved"] = pd.to_numeric(rows["prob_improved"], errors="raise")
            if not (rows.target_season.eq(2026).all() and rows.baseline.eq(0.5).all()
                    and rows.prob_improved.between(0, 1).all()):
                raise ValueError("Invalid locked forecast")
        except (OSError, KeyError, ValueError):
            st.warning("The locked playoff forecast is unavailable.")
            return

        st.write("Chance that adding prior shot counts lowers the average loss across playoff overtime games.")
        for column, (metric, row) in zip(st.columns(2), rows.iterrows()):
            label = "Lower log loss" if metric == "log_loss" else "Lower Brier score"
            difference = 100 * (row.prob_improved - row.baseline)
            column.metric(label, probability_label(row.prob_improved),
                          delta=f"{difference_label(difference)} vs. 50/50")
        st.caption("Locked December 3, 2026. Each overtime game counts equally.")


def win_prob_chart(
    game_df: pd.DataFrame,
    home_team: str,
    away_team: str,
    goals_df: pd.DataFrame,
) -> go.Figure:
    t = game_df["time_elapsed_s"] / 60   # minutes

    fig = go.Figure()

    for column, label, dash in (
        ("state_home_win_prob", "Game state only", "dash"),
        ("home_win_prob", "With prior shot counts", "solid"),
    ):
        fig.add_trace(go.Scatter(
            x=t, y=game_df[column], name=f"{home_team} · {label}",
            mode="lines+markers", marker=dict(size=3), connectgaps=False,
            line=dict(width=2, dash=dash),
            hovertemplate="%{y:.2%}<extra>%{fullData.name}</extra>",
            text=game_df["difference_pp"].map(difference_label),
        ))
    fig.data[1].hovertemplate = "%{y:.2%} (difference %{text})<extra>%{fullData.name}</extra>"
    fig.add_trace(go.Scatter(
        x=t, y=1 - game_df["home_win_prob"], name=f"{away_team} · With prior shot counts",
        visible="legendonly", mode="lines+markers", marker=dict(size=3), connectgaps=False,
        line=dict(color=AWAY_COLOR, width=2), hovertemplate="%{y:.2%}<extra>%{fullData.name}</extra>",
    ))

    # 50-50 line
    fig.add_hline(
        y=0.5, line_dash="dot", line_color="gray", line_width=1,
        annotation_text="50 / 50", annotation_position="right",
    )

    # Period separators
    for p_end_min in [20, 40]:
        fig.add_vline(
            x=p_end_min, line_dash="dash", line_color="lightgray", line_width=1,
        )

    # Goal markers
    if not goals_df.empty and "time_elapsed_s" in goals_df.columns:
        for _, goal in goals_df.iterrows():
            gtime = goal["time_elapsed_s"] / 60
            is_home = str(goal.get("team", "")).upper() == "HOME"
            color = HOME_COLOR if is_home else AWAY_COLOR
            scorer = str(goal.get("shooter_name", goal.get("team", "Goal")))
            fig.add_vline(
                x=gtime,
                line_color=color,
                line_width=2,
                annotation_text=f"Goal · {scorer}",
                annotation_textangle=-90,
                annotation_font_size=10,
                annotation_font_color=color,
            )

    fig.update_layout(
        title=dict(text=f"Win Probability — {away_team} @ {home_team}", font_size=16),
        xaxis=dict(title="Minutes elapsed", range=[0, t.max() + 1], ticksuffix="'"),
        yaxis=dict(title="Win probability", tickformat=".0%", range=[0, 1]),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        height=380,
        margin=dict(t=60, b=40, l=60, r=40),
    )
    return fig


# ---------------------------------------------------------------------------
# Plotly: xG differential chart
# ---------------------------------------------------------------------------

def xg_diff_chart(
    game_df: pd.DataFrame,
    home_team: str,
    away_team: str,
) -> go.Figure:
    if "cumulative_home_xg" not in game_df.columns or "cumulative_away_xg" not in game_df.columns:
        return None

    t    = game_df["time_elapsed_s"] / 60
    diff = game_df["cumulative_home_xg"] - game_df["cumulative_away_xg"]

    pos  = diff.clip(lower=0)
    neg  = diff.clip(upper=0)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=t, y=pos, fill="tozeroy",
        fillcolor=f"rgba(31, 119, 180, 0.25)",
        line=dict(color=HOME_COLOR, width=1),
        name=f"{home_team} ahead",
        hovertemplate="xG diff: %{y:+.3f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=t, y=neg, fill="tozeroy",
        fillcolor=f"rgba(214, 39, 40, 0.25)",
        line=dict(color=AWAY_COLOR, width=1),
        name=f"{away_team} ahead",
        hovertemplate="xG diff: %{y:+.3f}<extra></extra>",
    ))
    fig.add_hline(y=0, line_color="gray", line_width=1)

    for p_end_min in [20, 40]:
        fig.add_vline(x=p_end_min, line_dash="dash", line_color="lightgray", line_width=1)

    fig.update_layout(
        title=dict(text=f"Cumulative xG Differential ({home_team} − {away_team})", font_size=14),
        xaxis=dict(title="Minutes elapsed", ticksuffix="'"),
        yaxis=dict(title="xG differential"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        height=280,
        margin=dict(t=50, b=40, l=60, r=40),
    )
    return fig


# ---------------------------------------------------------------------------
# Plotly: shot momentum chart (rolling shots last 5 min)
# ---------------------------------------------------------------------------

def momentum_chart(game_df: pd.DataFrame, home_team: str, away_team: str):
    h_col = next((c for c in ["shots_last_5min_home", "shots_5min_home"] if c in game_df.columns), None)
    a_col = next((c for c in ["shots_last_5min_away", "shots_5min_away"] if c in game_df.columns), None)
    if h_col is None or a_col is None:
        return None

    t = game_df["time_elapsed_s"] / 60

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t, y=game_df[h_col],
        line=dict(color=HOME_COLOR, width=2),
        name=f"{home_team} shots (5 min)",
    ))
    fig.add_trace(go.Scatter(
        x=t, y=game_df[a_col],
        line=dict(color=AWAY_COLOR, width=2),
        name=f"{away_team} shots (5 min)",
    ))
    fig.update_layout(
        title=dict(text="Shot Momentum (rolling 5-minute window)", font_size=14),
        xaxis=dict(title="Minutes elapsed", ticksuffix="'"),
        yaxis=dict(title="Shots (last 5 min)"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        height=250,
        margin=dict(t=50, b=40, l=60, r=40),
    )
    return fig


def show_snapshot(row):
    st.caption(f"Shot ID {row.get('shot_id') if pd.notna(row.get('shot_id')) else 'unavailable'} · Period {int(row['period'])} · "
               f"{int(row['time_elapsed_s'])} seconds elapsed")
    state, counts, difference = st.columns(3)
    state.metric("Home win · Game state only", probability_label(row["state_home_win_prob"]))
    counts.metric("Home win · With prior shot counts", probability_label(row["home_win_prob"]))
    difference.metric("With counts − state only", difference_label(row["difference_pp"]))
    if pd.isna(row["home_win_prob"]):
        return
    contributions = row.filter(like=CONTRIBUTION_PREFIX).dropna().astype(float)
    if contributions.empty:
        st.info("Feature contributions are unavailable for this shot.")
        return
    contributions.index = [
        name.removeprefix(CONTRIBUTION_PREFIX).split("__", 1)[-1] for name in contributions.index
    ]
    top = contributions.loc[contributions.abs().nlargest(10).index].sort_values()
    fig = go.Figure(go.Bar(
        x=top.values, y=top.index, orientation="h",
        marker_color=[HOME_COLOR if value > 0 else AWAY_COLOR for value in top],
    ))
    fig.update_layout(title="Shot-count model contributions before calibration",
                      xaxis_title="Contribution to home win log-odds", height=340,
                      margin=dict(l=180, t=50, b=45, r=30))
    st.plotly_chart(fig, use_container_width=True)


def main():
    st.title("NHL win probability replay")
    competition = st.sidebar.radio("Competition", ["Regular season", "Playoffs"])
    if competition == "Playoffs":
        show_playoff_forecast()
    st.caption("Pre-shot estimates from the chronological XGBoost study · Shot data by MoneyPuck.com")

    states_path = DATA_PROCESSED / "game_states.parquet"
    if not states_path.is_file():
        st.error("Game states unavailable. Run the preprocessing pipeline to create game_states.parquet.")
        return
    stamp = states_path.stat().st_mtime_ns
    games = game_catalog(states_path, stamp)
    if games.empty:
        st.info("No games are available for replay.")
        return

    season = st.sidebar.selectbox("Season starting year", sorted(games["season"].unique(), reverse=True))
    games = games.loc[games["season"].eq(season) & games["is_playoff_game"].eq(competition == "Playoffs")]
    if games.empty:
        st.info(f"No {competition.lower()} games for the selected season.")
        return
    teams = sorted(set(games["away_team_code"]) | set(games["home_team_code"]))
    team = st.sidebar.selectbox("Team", ["All", *teams])
    if team != "All":
        games = games.loc[games["away_team_code"].eq(team) | games["home_team_code"].eq(team)]
    labels = {g.game_id_unique: f"{g.away_team_code} @ {g.home_team_code} ({g.game_id_unique})"
              for g in games.itertuples()}
    game_id = st.sidebar.selectbox("Game", list(labels), format_func=labels.get)
    game = read_game(states_path, stamp, game_id).rename(columns={"time_elapsed": "time_elapsed_s"})
    # State generation writes equal-clock shots in MoneyPuck event order.
    game = game.sort_values("time_elapsed_s", kind="stable").copy()
    home, away = game.iloc[0][["home_team_code", "away_team_code"]]
    st.subheader(f"{away} at {home} · {competition}")

    replay_path = DATA_PROCESSED / REPLAY_FILE
    problem = None
    if season not in (2022, 2023, 2024, 2025):
        problem = "The study exports held-out predictions for season starting years 2022–2025."
    else:
        try:
            scores = read_game(replay_path, replay_path.stat().st_mtime_ns, game_id)
            game = match_predictions(game, scores)
        except FileNotFoundError:
            problem = "Run notebook 04 through its final replay export cell."
        except (ArrowException, OSError, ValueError, KeyError) as exc:
            problem = f"The replay export could not be matched. {exc}"
    if problem:
        game[["home_win_prob", "state_home_win_prob", "difference_pp"]] = float("nan")
        st.warning(f"Predictions unavailable. {problem}")
    else:
        for column, label in (("home_win_prob", "Shot-count"), ("state_home_win_prob", "State-only")):
            missing = game[column].isna().sum()
            if missing:
                st.warning(f"{label} prediction unavailable for {missing} of {len(game)} shots.")
        if "state_home_win_prob" not in scores:
            st.info("Run notebook 04 through its replay export cell to add the state-only model.")

    last = game.iloc[-1]
    score, home_probability, away_probability, result = st.columns(4)
    score.metric("Score before last shot",
                 f"{away} {int(last['away_team_goals'])} – {home} {int(last['home_team_goals'])}")
    home_probability.metric(f"{home} before last shot · With prior counts", probability_label(last["home_win_prob"]))
    away_probability.metric(f"{away} before last shot · With prior counts", probability_label(1 - last["home_win_prob"]))
    result.metric("Game winner", home if last["target_home_win"] else away)

    if game[["state_home_win_prob", "home_win_prob"]].notna().any().any():
        goals = pd.DataFrame()
        shots_path = DATA_PROCESSED / "shots_cleaned.parquet"
        if shots_path.is_file():
            try:
                shots = read_game(shots_path, shots_path.stat().st_mtime_ns, game_id,
                                  columns=["time_elapsed", "team", "shooter_name", "is_goal"])
                goals = shots.loc[shots["is_goal"]].rename(columns={"time_elapsed": "time_elapsed_s"})
            except (ArrowException, OSError, KeyError) as exc:
                st.caption(f"Goal markers unavailable. {exc}")
        st.plotly_chart(win_prob_chart(game, home, away, goals), use_container_width=True)

    left, right = st.columns(2)
    for column, figure in ((left, xg_diff_chart(game, home, away)),
                           (right, momentum_chart(game, home, away))):
        if figure is not None:
            column.plotly_chart(figure, use_container_width=True)
    with st.expander("Inspect a shot and its model contributions"):
        position = st.selectbox("Shot in game", range(1, len(game) + 1))
        show_snapshot(game.iloc[position - 1])
    with st.expander("Shot states and model comparison"):
        columns = [*SHOT_KEY, "time_elapsed_s", "period", "score_differential", "strength_state"]
        table = game.reindex(columns=columns).copy()
        table["Home win · Game state only"] = game["state_home_win_prob"].map(probability_label)
        table["Home win · With prior shot counts"] = game["home_win_prob"].map(probability_label)
        table["With counts − state only (pp)"] = game["difference_pp"].map(difference_label)
        st.dataframe(table, hide_index=True, use_container_width=True)
    st.sidebar.caption("Game state only and state + prior shot counts · Platt calibration. "
                       "Refit on 2014–2019 and calibrated on 2020–2021 season starts.")


if __name__ == "__main__":
    main()
