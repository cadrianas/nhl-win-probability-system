# NHL Win Probability Project 🏒

A project to estimate NHL win probabilities immediately before recorded shot events using game states and prior shot data.

## Project Overview

This project transforms raw NHL shot data (MoneyPuck) into a calibrated win probability model. It follows a structured multi-phase pipeline from data cleaning to an interactive dashboard.

## Study Questions

1. Does shot history improve win predictions beyond score, time, and skater counts?
2. When are win probabilities least reliable?
3. How well does a model transfer to later seasons?

The study evaluates historical games at recorded shot events. Predictions use information available immediately before each shot and exclude the current shot and its outcome. A live data feed is not part of the current study.

A first chronological logistic-regression comparison is documented in the [guided baseline notebook](notebooks/03_logistic_win_probability_baseline.ipynb). On the held-out 2022–23 seasons, cumulative prior shot counts produced a small improvement over game state alone; adding cumulative xG showed little additional gain. Game-level bootstrap intervals quantify uncertainty. The xG comparison remains provisional while the supplied xG model's season-by-season provenance is checked.

The guided [XGBoost comparison](notebooks/04_xgboost_win_probability_comparison.ipynb) also finds a small point improvement from prior shot counts: held-out shot-weighted log loss changes from 0.49067 to 0.49012. However, all paired game-bootstrap intervals for log loss and Brier score include zero, so the validation does not establish a dependable gain. The 2024–25 and 2025–26 transfer point estimates also favour shot counts, without intervals. Context-specific reliability analysis remains to be done. Bayesian modelling is a later extension; network modelling is deferred. See the [study specification](docs/study_specification.md) and [work plan](docs/work_plan.md) for the protocol and remaining milestones.

## Data Source

Shot data were downloaded from [MoneyPuck.com](https://moneypuck.com/data.htm). See [data documentation](data/README.md) for source details and season naming conventions.

## Project Structure

The project follows a standardized directory structure managed via `src/utils/paths.py`:

```text
├── data/               # Data storage (Git ignored)
│   ├── raw/            # Original shots.csv files
│   ├── interim/        # Intermediate game states
│   └── processed/      # Cleaned shots and engineered features
├── results/            # Model artifacts and analysis
│   ├── models/         # Trained .pkl and .json models
│   ├── metrics/        # Performance reports and JSON metrics
│   ├── plots/          # Calibration curves and visualizations
│   ├── phase2/         # Feature engineering statistics
│   └── tuning/         # Hyperparameter optimization results
├── src/                # Source code
│   ├── preprocessing/  # Data cleaning and state generation
│   ├── features/       # Feature engineering with Polars
│   ├── models/         # Baseline model training and evaluation
│   ├── hyperparameter_tuning/ # Optuna-based optimization
│   ├── calibration/    # Probability calibration (Isotonic/Sigmoid)
│   ├── dashboard/      # Streamlit interactive dashboard
│   └── utils/          # Centralized path management
├── requirements.txt    # Project dependencies
└── README.md           # This file
```

## Installation

1. Clone the repository.
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

The requirements include XGBoost for the guided model-comparison notebook. The older exploratory pipeline may need separate optional packages such as LightGBM, Optuna, or SHAP.

## Execution Pipeline

The project is executed in sequential phases:

### Phase 1: Data Preprocessing
Cleans raw shot data and generates game state snapshots.
- `python src/preprocessing/clean_shots.py`
- `python src/preprocessing/create_game_states.py`

### Phase 2: Feature Engineering
Uses Polars for high-performance feature creation, including context and interaction features.
- `python src/features/main.py`

### Phase 3: Baseline Models
Trains and compares initial models (Logistic Regression, XGBoost, LightGBM).
- `python src/models/models_main.py`

### Phase 4: Hyperparameter Tuning
Optimizes model performance using Bayesian search with Optuna.
- `python src/hyperparameter_tuning/hyperparameter_tuning.py`

### Phase 5: Probability Calibration
Ensures predicted probabilities reflect true frequencies using Isotonic Regression.
- `python src/calibration/calibration.py`

### Historical replay dashboard

Run the [chronological XGBoost notebook](notebooks/04_xgboost_win_probability_comparison.ipynb) through its final cell after creating `data/processed/game_states.parquet`. It writes `data/processed/xgboost_shot_count_replay.parquet` with both frozen XGBoost models’ Platt-calibrated home-win probabilities. Each shot row carries `state_home_win_prob` (game state only), `home_win_prob` (state plus prior shot counts), and `difference_pp` (100 times the latter minus the former, using unrounded probabilities). The cell checks the saved probabilities against the notebook predictions for every held-out shot and reports game counts, shot counts, and maximum absolute difference separately for regular-season and playoff games.

Launch the dashboard from the project root.

```bash
python -m streamlit run src/dashboard/streamlit_app.py
```

Select a season and **Regular season** or **Playoffs**. Each estimate is the home team's win probability immediately before the identified shot. Probability coverage spans the final validation seasons (starting years 2022 and 2023) and transfer seasons (2024 and 2025). Earlier games can be inspected with their predictions marked unavailable. The timeline leaves gaps for missing or ambiguous matches on `(game_id_unique, shot_id)`. The timeline, shot inspector, and shot table compare the models. A missing prediction makes the difference unavailable. Shot-level feature contributions describe the shot-count model’s log-odds before calibration.

Run the replay regression tests with `python -m unittest -v src.tests.test_replay`. They use small local fixtures, including regular-season and playoff games sharing shot IDs. After running notebook 04, use `python -m unittest -v src.tests.test_overtime_replays` to check the export, shot table, and winning-shot inspector for Buffalo game 202320040 and Islanders game 202330144 against the keyed study predictions.

### Held-out overtime evaluation

After building the two-model replay export, run `python -m src.models.evaluate_overtime` from the project root. The [OT comparison](results/metrics/overtime_model_comparison.csv) covers pre-shot states in periods 4 and later for eligible games in seasons starting in 2022–2025. The study excludes regular-season shootout games. The output includes final validation (2022 and 2023), individual seasons, and a descriptive four-season summary.

Lower log loss and Brier score are better. Negative differences favor prior shot counts. Each competition has 10,000 paired game-bootstrap draws within each season, with 95% percentile intervals conditional on the fitted models. Each sampled game contributes all its OT shots. Shot-weighted estimates describe a typical recorded OT attempt, and equal-game estimates give every eligible game the same influence. Columns beginning with `bayes_` use a separate game-level Bayesian bootstrap with Dirichlet weights within season and fixed season game totals. The seed is 20261201.

Across 796 regular-season and 82 playoff OT games, both four-season difference intervals include zero for both metrics. In playoff final validation, prior counts raised shot-weighted log loss by 0.0213 and Brier score by 0.0105. The playoff point estimates changed direction in both subsequent transfer seasons. The overtime analysis followed inspection of example replays and is exploratory.

### Partially pooled overtime effects by season

Run `python -m src.models.hierarchical_overtime` after building the replay export. Each OT game contributes one observation per metric, its mean pre-shot loss with prior counts minus its mean state-only loss. Negative differences favor prior counts. The [season estimates and adjacent-season contrasts](results/metrics/hierarchical_overtime.csv) and [interval plot](results/plots/hierarchical_overtime.png) cover the four season starts from 2022 through 2025.

Four independent Gaussian hierarchies combine seasons within one competition and one loss metric each. Game differences have season-specific means and a common residual SD within each fit. Season means have a normal distribution around the competition mean. Independent priors are centered normal for the competition mean and half-normal for the season and game SDs. Prior scales in that order are (0.05, 0.015, 0.10) for log loss and (0.025, 0.0075, 0.05) for Brier score. Tighter and wider fits halve and double the season-SD prior scale. The calculation integrates over both SDs by quadrature and reports posterior means, equal-tailed 95% credible intervals, and the probability that the signed quantity is negative. For an adjacent-season contrast, a negative value means prior counts became more favorable in the later season. This retrospective pooling uses all four observed seasons; the underlying predictions remain frozen. See the [normal random-effects model background](https://www.jstatsoft.org/article/view/v093i06).

All regular-season intervals include zero. Regular-season game differences also have heavier tails than the Gaussian likelihood implies, so the earlier equal-game bootstrap provides a distributional sensitivity check. In the 2022–23 playoffs, both metrics favor state only. In each of the next three playoffs, posterior mean differences favor counts, with intervals spanning zero. Under the tighter pooling prior, the 2022–23 playoff intervals also include zero. The game-level model assumes conditional independence across games, including games from the same playoff series.

### What changed in playoff overtime

Run `python -m src.models.diagnose_playoff_overtime` after building the paired replay export. It compares 2022–23 with the next three playoffs, giving each game equal weight. Each OT shot carries weight 1 divided by the number of OT shots in its game. Subgroup means normalize those weights within the cell. Subgroup contributions use the whole cohort denominator and sum to the observed season difference. A game can visit multiple cells. The differential is home minus away cumulative recorded attempts from the start of the game, measured before the current shot. The five exploratory bands use boundaries at −15, −5, +5 and +15, with leads of at least 15 at either extreme.

The [subgroup breakdown](results/metrics/playoff_ot_subgroups.csv) includes each season, the three later seasons pooled, OT period, differential band, and their intersections. First OT accounts for about 78% of the log-loss shift. Applying the early season’s band weights to later within-band losses leaves the later estimate nearly identical. Third and fourth OT were observed in a single early game and in zero later games.

The [season contrast](results/metrics/playoff_ot_season_contrast.csv) includes paired 95% percentile bootstrap intervals for both games (`ci_low/high`) and whole series (`series_ci_low/high`). In each of 10,000 draws, each season contributes its observed number of sampling units selected with replacement. Series draws keep all eligible OT games from each selected matchup together, with multiplicity. Cohort means use the number of game copies in that draw. The series intervals for the later-minus-earlier change are [−0.05051, −0.01374] for log loss and [−0.02469, −0.00689] for Brier score. The [game influence table](results/metrics/playoff_ot_games.csv) reports raw leave-one-out estimates and refits of the earlier Bayesian 2023–24 versus 2022–23 contrast. The [deletion bounds](results/metrics/playoff_ot_deletions.csv) cover the most and least favorable later-minus-first raw differences after any one, two, or three games are removed in total. These are exploratory comparisons of the two frozen fits. The game bootstrap treats games as independent within season. The series bootstrap allows dependence within a matchup and treats the series as independent within season.

The same command produces the [leave-one-series-out report](results/metrics/playoff_ot_series.csv). A series is an unordered club pairing within one season. Each row removes all eligible OT games from that series, then recomputes the equal-game means for 2022–23 and the next three playoffs combined. The signed change from the full contrast measures that series’ influence. Across all 51 deletions, the later-minus-earlier contrast ranges from −0.03654 to −0.02822 for log loss and −0.01794 to −0.01387 for Brier score.

The [later-playoff series bootstrap](results/metrics/playoff_ot_later_series_bootstrap.csv) compares the models directly in 2023–24, 2024–25 and 2025–26, both separately and pooled. Each game contributes its mean OT loss difference (with counts minus state only). The pooled estimate across 58 games in 37 series is −0.00905 for log loss (95% interval −0.01892 to +0.00056) and −0.00454 for Brier score (−0.00936 to +0.00017). All three seasons favor counts on both point estimates. Each seasonal interval and each pooled interval includes zero.

Run `python -m src.models.hierarchical_playoff_series` for the [Bayesian later-playoff estimates](results/metrics/later_playoff_ot_hierarchical_series.csv). For each metric, the response is one paired OT loss difference per game. Games share a normally distributed series intercept around their season mean, and the three season means share a normally distributed overall mean. The season estimates average over series variation. The pooled estimate weights their joint posterior by the observed OT game counts (16, 20 and 22). The likelihood assumes a common Gaussian game residual within series. The log-loss priors are a zero-centered normal with SD 0.05 for the overall mean and independent half-normals with scales 0.015 for each group SD and 0.10 for the game SD. The Brier priors use half those scales. The tighter and wider fits halve and double both group scales together. The primary pooled posterior probability of lower loss with counts is 97.47% for log loss and 97.77% for Brier score. These estimates describe the three later seasons selected after examining the early-versus-later contrast.

The same command exports [new playoff OT season predictions](results/metrics/new_playoff_ot_season_predictions.csv) under the four-season and later-three-season fits. Both add a fresh season effect drawn from the fitted distribution. `new_season_mean` averages over possible games and series in that season. `new_season_observed` predicts the equal-game score difference that would actually be measured. For the latter, each fit gives equal probability to each of the four observed layouts of OT games per series and draws fresh series and game effects. With series sizes (n_j) and (N) total games, the additional sampling variance is the series variance times the sum of squared game shares plus the game variance divided by (N). Under the primary priors, the chances of observing lower log loss and Brier score are 53.7% and 54.2% using all seasons, and 78.3% and 78.8% using the three later seasons.

The [leave-one-season-out forecasts](results/metrics/playoff_ot_leave_one_season_out.csv) use the primary priors and predict the observed equal-game loss difference in each held-out playoff season. Each fit uses only the other three seasons for both loss data and possible OT series sizes. The model gave 78% probability to improvement on each metric for 2022–23, when both losses increased beyond their upper 95% predictive bounds. For each later holdout the chances of improvement were 48% to the nearest percentage point, and both observed losses decreased within the predictive intervals. The columns `direction_brier` and `direction_log_loss` score the probability assigned to the binary season-level improvement outcome. Each season contributes once per metric.

The [chronological playoff forecasts](results/metrics/playoff_ot_chronological_forecasts.csv) start with 2022–23 and add each season only after scoring its forecast. Every fit uses the same primary priors and draws possible OT series sizes exclusively from earlier seasons. The predicted chances of observing lower log loss were 14.3%, 38.8% and 48.2% for 2023–24 through 2025–26, respectively. The corresponding Brier score probabilities were 14.5%, 39.2% and 48.5%. Prior counts improved both observed scores in all three seasons. Every outcome fell within its 95% predictive interval.

The [chronological recency comparison](results/metrics/playoff_ot_recency_comparison.csv) tests half-lives of 0.5, 1 and 2 seasons against the current model and a fixed 50/50 forecast. Each earlier season's marginal likelihood receives weight 2 raised to the power of minus its age divided by the half-life, with age zero for the most recent training season. Each fit uses the same priors and gives equal probability to each training season's layout of OT games per series. Counts improved both observed OT scores in all three held-out seasons. No half-life beat 50/50 in 2023–24, only the half-season setting beat it in 2024–25, and all three beat it in 2025–26. Giving each forecast season equal weight, 50/50 had the lowest average direction log loss and Brier score for both targets.

The same export includes the rule `50_50_then_half_season`. It forecasts 50% with one completed playoff season and uses the half-season half-life from two completed seasons onward. It tied 50/50 in 2023–24 and scored better on both targets in each of the next two seasons. For predicting lower OT log loss, its mean forecast log loss was 0.551 and its mean forecast Brier score was 0.181. For predicting lower OT Brier score, the corresponding means were 0.550 and 0.180. The fixed 50/50 forecast scored 0.693 and 0.250. The rule was proposed after examining these holdouts, so the comparison is exploratory.

### Locked forecast for the 2026–27 playoffs

On December 3, 2026, we locked `50_50_then_half_season` and recorded the [forecast probabilities](results/metrics/playoff_ot_2026_27_locked_forecast.csv). With one completed season the rule forecasts 50%. From two seasons onward it uses the primary series-within-season model with a half-season likelihood half-life. The four season weights from 2022–23 through 2025–26 are 1/64, 1/16, 1/4 and 1. Each observed layout of OT games per series remains equally likely for the new season. The forecast probabilities are 68.08% for lower log loss and 68.71% for lower Brier score with prior counts.

Evaluate each forecast against 50% when the 2026–27 playoffs are complete. For each frozen shot model, average loss across eligible OT shots within each game, then equally across games. Improvement means a strictly lower season score with counts. Grade the two recorded probabilities separately with binary log loss and Brier score. Run `python -m src.models.forecast_playoff_ot` to reproduce the dated forecast on stdout.

## Path Management

This project uses a centralized path management system in `src/utils/paths.py`. Always import paths from this module to ensure the project remains portable:

```python
from src.utils.paths import DATA_PROCESSED, RESULTS_MODELS, ensure_directories

ensure_directories()  # Call at the start of scripts
```

*The project is being revised according to the study specification and work plan. LSTM models and workflow automation are not current milestones.*

*Note: Google Jules was used in this project*
