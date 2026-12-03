"""Regression tests for prediction identity, coverage, and competition selection."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.dashboard.replay import FEATURE_SET, REPLAY_FILE, export_study_replay, match_predictions
from src.utils.paths import SRC_DASHBOARD


class ReplayMatchingTests(unittest.TestCase):
    def test_keys_survive_shuffling_repeated_shot_ids_and_tied_times(self):
        states = pd.DataFrame({"game_id_unique": [10, 20, 10], "shot_id": [3, 3, 2],
                               "time_elapsed": [40, 14, 40]}, index=[8, 1, 4])
        predictions = states.assign(home_win_prob=[0.5, 0.9, 0.3]).iloc[::-1]
        result = match_predictions(states, predictions)
        self.assertEqual(result["home_win_prob"].tolist(), [0.5, 0.9, 0.3])
        self.assertEqual(result["shot_id"].tolist(), [3, 3, 2])

    def test_ambiguous_missing_or_invalid_scores_are_unavailable(self):
        states = pd.DataFrame({"game_id_unique": 12, "shot_id": [1, 2, 2, 3, 4, 5, 6, None, 7]})
        scores = pd.DataFrame({"game_id_unique": 12, "shot_id": [1, 1, 2, 3, 4, 5, None, 7],
                               "home_win_prob": [0.3, 0.3, 0.5, -1, 2, np.inf, 0.9, 0.0],
                               "shap__time": 1.0})
        result = match_predictions(states, scores)
        self.assertEqual(len(result), len(states))
        self.assertTrue(result.iloc[:-1][["home_win_prob", "shap__time"]].isna().all().all())
        self.assertEqual(result.iloc[-1]["home_win_prob"], 0.0)

    def test_legacy_unkeyed_predictions_fail_explicitly(self):
        states = pd.DataFrame({"game_id_unique": [11], "shot_id": [2]})
        with self.assertRaisesRegex(ValueError, "shot_id"):
            match_predictions(states, pd.DataFrame({"game_id_unique": [11], "home_win_prob": [0.5]}))


class FrozenModelExportTests(unittest.TestCase):
    def test_round_trip_by_competition_and_failed_replacement(self):
        from scipy.special import logit
        from sklearn.compose import ColumnTransformer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from xgboost import XGBClassifier

        # Fit once, calibrate on later games, and compare only on held-out games.
        seasons = np.repeat([2018, 2020, 2022], 12)
        data = pd.DataFrame({
            "season": seasons,
            "game_id_unique": seasons * 100 + np.tile(np.repeat(range(4), 3), 3),
            "shot_id": np.tile([1, 2, 3], 12),
            "is_playoff_game": np.tile(np.repeat([False, False, True, True], 3), 3),
            "score_differential": np.tile([-2, -1, 0, 0, 1, 2], 6),
            "target_home_win": np.tile([0, 0, 0, 1, 1, 1], 6),
        })
        features = ["score_differential"]
        fit, calibration, held = [data.loc[data.season.eq(year)] for year in (2018, 2020, 2022)]
        model = Pipeline([
            ("preprocess", ColumnTransformer([("state", "passthrough", features)])),
            ("model", XGBClassifier(n_estimators=3, max_depth=2, n_jobs=1)),
        ]).fit(fit[features], fit.target_home_win)
        calibration_odds = logit(model.predict_proba(calibration[features])[:, 1])
        platt = LogisticRegression().fit(calibration_odds.reshape(-1, 1), calibration.target_home_win)
        held_odds = logit(model.predict_proba(held[features])[:, 1])
        reference = held[["game_id_unique", "shot_id"]].assign(
            feature_set=FEATURE_SET, probability_platt=platt.predict_proba(held_odds.reshape(-1, 1))[:, 1]
        ).sample(frac=1, random_state=42)
        baseline = reference.assign(feature_set="state", probability_platt=np.linspace(0.3, 0.7, len(reference)))
        reference = pd.concat([baseline, reference], ignore_index=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / REPLAY_FILE
            report = export_study_replay(held, features, model, platt, reference, path)
            self.assertEqual(report.competition.tolist(), ["Regular season", "Playoffs"])
            self.assertEqual(report.games.tolist(), [2, 2])
            self.assertEqual(report.shots.tolist(), [6, 6])
            self.assertTrue(report.max_probability_difference.eq(0).all())
            saved = pd.read_parquet(path).set_index(["game_id_unique", "shot_id"]).sort_index()
            expected_state = baseline.set_index(["game_id_unique", "shot_id"]).sort_index().probability_platt
            np.testing.assert_array_equal(saved.state_home_win_prob, expected_state)
            np.testing.assert_allclose(saved.difference_pp, 100 * (saved.home_win_prob - expected_state))
            before = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "Both study models"):
                export_study_replay(held, features, model, platt, reference.iloc[1:], path)
            self.assertEqual(path.read_bytes(), before)
            reference.loc[reference.game_id_unique.eq(held.game_id_unique.max()), "probability_platt"] = 0
            with self.assertRaisesRegex(ValueError, "Playoffs replay disagrees"):
                export_study_replay(held, features, model, platt, reference, path)
            self.assertEqual(path.read_bytes(), before)


class ReplayDashboardTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        states = pd.DataFrame({
            "game_id_unique": [11, 11, 22, 22], "shot_id": [2, 4, 2, 4],
            "is_playoff_game": [False, False, True, True], "season": 2022,
            "home_team_code": "NYR", "away_team_code": "BOS", "time_elapsed": [2, 3, 1, 4],
            "home_team_goals": 0, "away_team_goals": 0, "target_home_win": True,
            "strength_state": "5v5", "score_differential": 0, "period": 1,
        })
        states.to_parquet(self.directory / "game_states.parquet", index=False)
        predictions = states[["game_id_unique", "shot_id"]].assign(
            home_win_prob=[0.5, 0.6, 0.25, 0.2], state_home_win_prob=[0.55, 0.5, 0.2, 0.2]
        )
        predictions.iloc[[3, 0, 2]].to_parquet(self.directory / REPLAY_FILE, index=False)
        paths = patch("src.utils.paths.DATA_PROCESSED", self.directory)
        paths.start()
        self.addCleanup(paths.stop)
        self.app = AppTest.from_file(str(SRC_DASHBOARD / "streamlit_app.py"), default_timeout=20)

    def test_regular_season_partial_coverage(self):
        app = self.app.run()
        self.assertFalse(app.exception)
        self.assertEqual(app.sidebar.radio[0].value, "Regular season")
        self.assertNotIn("Lower log loss", [metric.label for metric in app.metric])
        self.assertEqual(app.sidebar.selectbox[-1].value, 11)
        self.assertIn("1 of 2 shots", app.warning[0].value)
        self.assertEqual(app.metric[1].value, "Unavailable")
        self.assertEqual([x.value for x in app.metric[-3:]], ["55.00%", "50.00%", "-5.00 pp"])
        app.main.selectbox[0].set_value(2).run()
        self.assertEqual(app.metric[-1].value, "Unavailable")

    def test_playoffs_only(self):
        app = self.app.run()
        app.sidebar.radio[0].set_value("Playoffs").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.sidebar.selectbox[-1].value, 22)
        self.assertFalse(app.warning)
        metrics = {m.label: m for m in app.metric}
        self.assertEqual(metrics["NYR before last shot · With prior counts"].value, "20.00%")
        self.assertEqual((metrics["Lower log loss"].value, metrics["Lower log loss"].delta),
                         ("68.08%", "+18.08 pp vs. 50/50"))
        self.assertEqual((metrics["Lower Brier score"].value, metrics["Lower Brier score"].delta),
                         ("68.71%", "+18.71 pp vs. 50/50"))
        self.assertEqual([x.value for x in app.metric[-3:]], ["20.00%", "25.00%", "+5.00 pp"])
        self.assertEqual(app.dataframe[0].value.iloc[-1, -1], "+0.00 pp")

    def test_forecast_visible_without_game_states(self):
        (self.directory / "game_states.parquet").unlink()
        app = self.app.run()
        app.sidebar.radio[0].set_value("Playoffs").run()
        self.assertFalse(app.exception)
        self.assertEqual([m.value for m in app.metric], ["68.08%", "68.71%"])

    def test_missing_forecast_keeps_replay_available(self):
        with patch("src.utils.paths.RESULTS_METRICS", self.directory):
            app = self.app.run()
            app.sidebar.radio[0].set_value("Playoffs").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.warning[0].value, "The locked playoff forecast is unavailable.")
        self.assertIn("Game winner", [m.label for m in app.metric])

    def test_one_missing_model_keeps_the_other_prediction(self):
        path = self.directory / REPLAY_FILE
        scores = pd.read_parquet(path)
        scores.loc[scores["game_id_unique"].eq(11), "home_win_prob"] = np.inf
        scores.to_parquet(path)
        app = self.app.run()
        self.assertFalse(app.exception)
        self.assertEqual([x.value for x in app.metric[-3:]], ["55.00%", "Unavailable", "Unavailable"])

    def test_older_export_still_shows_shot_count_predictions(self):
        path = self.directory / REPLAY_FILE
        pd.read_parquet(path).drop(columns="state_home_win_prob").to_parquet(path)
        app = self.app.run()
        self.assertFalse(app.exception)
        self.assertEqual([x.value for x in app.metric[-3:]], ["Unavailable", "50.00%", "Unavailable"])

    def test_absent_export_keeps_game_visible(self):
        (self.directory / REPLAY_FILE).unlink()
        app = self.app.run()
        self.assertFalse(app.exception)
        self.assertIn("Predictions unavailable", app.warning[0].value)
        self.assertEqual(app.metric[1].value, "Unavailable")
        self.assertEqual(app.metric[3].value, "NYR")


if __name__ == "__main__":
    unittest.main()
