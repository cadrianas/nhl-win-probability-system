"""Local integration checks against the keyed predictions from notebook 04."""

import os
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from streamlit.testing.v1 import AppTest

from src.dashboard.replay import FEATURE_SET, REPLAY_FILE, SHOT_KEY
from src.utils.paths import DATA_PROCESSED, SRC_DASHBOARD


class OvertimeReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = Path(os.environ.get(
            "NHL_STUDY_PREDICTIONS", DATA_PROCESSED / "baseline_xgboost_predictions.parquet"
        ))
        for path in (cls.reference, DATA_PROCESSED / REPLAY_FILE, DATA_PROCESSED / "game_states.parquet"):
            if not path.is_file():
                raise unittest.SkipTest(f"Local study artifact missing: {path.name}")
        if "shot_id" not in pq.read_schema(cls.reference).names:
            raise unittest.SkipTest("Regenerate keyed predictions with notebook 04.")

    def check_overtime(self, game_id, competition, period_counts):
        game_filter = [("game_id_unique", "=", game_id)]
        keys = pd.read_parquet(DATA_PROCESSED / "game_states.parquet", columns=SHOT_KEY + ["period"],
                               filters=game_filter + [("period", ">=", 4)]).set_index(SHOT_KEY)
        self.assertEqual(keys.period.value_counts().to_dict(), period_counts)
        study = pd.read_parquet(self.reference, filters=game_filter)
        reference = study.pivot(index=SHOT_KEY, columns="feature_set", values="probability_platt").loc[keys.index]
        state = reference["state"].astype(float)
        counts = reference[FEATURE_SET].astype(float)
        difference = (counts - state) * 100
        saved = pd.read_parquet(DATA_PROCESSED / REPLAY_FILE, filters=game_filter).set_index(SHOT_KEY).loc[keys.index]
        for column, expected in (("state_home_win_prob", state), ("home_win_prob", counts),
                                 ("difference_pp", difference)):
            np.testing.assert_allclose(saved[column], expected, atol=1e-7, rtol=0)

        app = AppTest.from_file(str(SRC_DASHBOARD / "streamlit_app.py"), default_timeout=40).run()
        app.sidebar.selectbox[0].set_value(2023).run()
        app.sidebar.radio[0].set_value(competition).run()
        app.sidebar.selectbox[-1].set_value(game_id).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.warning)
        shots = app.dataframe[0].value
        ot = shots.loc[shots.period.ge(4)].set_index(SHOT_KEY)
        self.assertEqual(ot.index.tolist(), keys.index.tolist())
        for label, series, fmt in (("Home win · Game state only", state, "{:.2%}"),
                                   ("Home win · With prior shot counts", counts, "{:.2%}"),
                                   ("With counts − state only (pp)", difference, "{:+.2f} pp")):
            self.assertEqual(ot[label].tolist(), series.map(fmt.format).tolist())
        app.main.selectbox[0].set_value(len(shots)).run()
        self.assertFalse(app.exception)
        self.assertEqual([metric.value for metric in app.metric[-3:]],
                         ot.iloc[-1, -3:].tolist())

    def test_buffalo_regular_season_overtime(self):
        self.check_overtime(202320040, "Regular season", {4: 4})

    def test_islanders_playoff_double_overtime(self):
        self.check_overtime(202330144, "Playoffs", {4: 37, 5: 3})
