# NHL win probability: study specification

## Aim

Estimate the probability that the home team wins an NHL game immediately before a recorded shot event. Assess whether shot history improves the estimates, when they are unreliable, and how well they transfer to later seasons.

This study evaluates historical games at recorded shot events. It does not yet implement a live data feed or evaluate predictions at every second of play.

## Research questions

| Question | Planned comparison |
|---|---|
| Does shot history improve win predictions? | Current game state alone versus the same inputs plus earlier shot counts and expected goals |
| When are win probabilities least reliable? | Predictive error and calibration across score differences, time remaining, and skater-count situations |
| How well does a model transfer to later seasons? | Train on earlier seasons and evaluate on subsequent seasons |

Use the same modelling method when comparing feature sets, so that the comparison measures the contribution of shot history rather than a change of algorithm. Added predictive information does not establish a causal effect of shot pressure on winning.

## Feature comparisons

| Inputs | Contribution being tested |
|---|---|
| Pre-shot score, time, skater counts, and empty-net state | Current game-state baseline |
| Game state + cumulative earlier shots by team | Shot-volume history |
| Game state + cumulative earlier shots and xG by team | Additional shot-quality information |

Start with cumulative history. Recent-window features are optional and must have a defined purpose before being added. Use the same model family, comparable tuning effort, and evaluation observations across comparisons. Verify the provenance of supplied xG estimates before making chronological prediction claims based on them.

## Deferred work

Bayesian modelling is the next methodological extension after the core study. A Bayesian baseline and hierarchical team effects are candidates, not current implementation tasks. Before estimating posterior uncertainty, explicitly address repeated observations sharing one game outcome; game-disjoint evaluation alone does not resolve that dependence.

The network extension and temporal_networks integration are deferred. The existing network exercise is retained as learning material, not a prerequisite for this study. No pregame network rating, Elo model, or one-observation-per-game Bayesian experiment is part of the active scope.

## Prediction timing and outcome

Each prediction is made immediately **before** a recorded shot event. The outcome is whether the home team eventually wins, including games decided in overtime. Exclude every regular-season game that reaches a shootout; shootout attempts are a separate prediction problem and are outside this study. The source outcome labels and coverage must be verified before modelling.

The MoneyPuck dictionary defines score fields as pre-shot. Candidate inputs are pre-shot score, elapsed time, regulation time remaining, current-period time remaining, skater counts, and empty-net state. In overtime, regulation time remaining is zero; the current-period clock is five minutes for regular-season overtime and twenty minutes for playoff overtime. Historical shot features must use only earlier events in the same game.

Exclude the current shot's outcome, location, type, and expected-goals estimate from a pre-shot prediction. Also exclude future-event fields, final-outcome fields, and other information unavailable at prediction time from predictors. The final outcome is used only as the target.

Events can share a timestamp. Order them by elapsed time, MoneyPuck event number, and shot ID as a tie-breaker before constructing history. Game identity is `(season, game_id)` until the derived `game_id_unique` key is available.

Sampling at shot events gives more observations to games and phases with more shots. Results therefore describe this observation scheme, not uniform coverage of game time.

## Data

Source: [MoneyPuck](https://moneypuck.com/data.htm). See [data provenance](../data/README.md), the [data dictionary](../MoneyPuck_Shot_Data_Dictionary.csv), and the [EDA notebook](../notebooks/01_raw_data_eda.ipynb).

Local files span season labels 2014–2025, meaning 2014–2015 through 2025–2026. The 2025–2026 file was recently downloaded and is complete; 2026–2027 is not included because that season has just started. The files contain goals, saved shots, and misses; blocked shots are excluded. They do not provide continuous player tracking or a complete passing history.

Identify games by `(season, game_id)`. Shot IDs repeat in several files, and one game-event key repeats in 2018–2019. Preserve raw files and resolve event identity before constructing counts or sequences.

The initial feature comparison does not require player handedness, position, or shift duration. Revisit their quality issues if those fields enter a later analysis. Prior xG values are supplied model estimates; assess their provenance and suitability for chronological evaluation before using them.

## Evaluation principles

- Preserve chronological order and keep each game within one data partition.
- Separate model fitting, tuning, probability calibration, and final evaluation using the agreed season assignments below.
- Evaluate baseline and extended feature sets on the same eligible observations.
- Report predictive error and calibration separately. Calibration concerns agreement between predicted probabilities and observed win frequencies, not certainty about individual outcomes.
- Account for repeated observations within games when estimating uncertainty. Choose the method before comparing results.
- Report the number of games as well as rows in situation-specific analyses.
- Treat a finding of little or no benefit from shot history as a valid result.
- Keep the calibrated model frozen for final validation and later-season transfer checks. Do not use those results to choose features or tune the model.

## Agreed chronological protocol

Use whole seasons and keep all observations from a game together. Season labels refer to the season's starting year.

| Role | Season labels | Procedure |
|---|---:|---|
| Initial model fitting | 2014–2017 | Fit candidate models on these four seasons. |
| Hyperparameter tuning | 2018–2019 | Select model settings without using later-season results. |
| Refit after tuning | 2014–2019 | Refit the selected model on the initial fitting and tuning seasons. |
| Probability calibration | 2020–2021 | Keep the refit model frozen; fit the calibration map on its predictions from these seasons. |
| Final validation | 2022–2023 | Evaluate the frozen, calibrated model once after choices are fixed. |
| Later-season transfer checks | 2024 and 2025, separately | Report each full season separately as untouched checks; do not use them to revise the model or protocol. |

Apply the same season assignments and eligible observations to all three feature sets. Tuning effort and model family must be comparable across them. The 2020–2021 calibration seasons are not used to fit model parameters.

## Agreed modeling and evaluation decisions

- Use regularized logistic regression as the interpretable baseline, with pre-specified nonlinear terms for score difference and time. Compare all feature sets under this same model. Use XGBoost as a flexible secondary model and compare its feature sets with the same tuning budget and objective.
- Tune predictive performance with log loss on 2018–2019. Report log loss and Brier score as primary metrics, reliability plots for calibration, and ROC-AUC as a secondary measure of ranking.
- Keep raw probabilities in the report. Fit Platt (sigmoid) calibration on frozen predictions from 2020–2021 as the primary calibration method; fit isotonic calibration as a sensitivity comparison. Never fit the calibrator on final validation or transfer seasons.
- Estimate uncertainty by resampling whole games and retaining all shot observations within each sampled game. For comparisons, use the same resampled games for each feature set and calculate paired metric differences. Stratify resampling by season when pooling seasons; also report season-specific results.
- Make shot-observation-weighted performance primary: it estimates performance at a randomly selected eligible shot event. Report equal-game-weighted scores as a sensitivity analysis so shot-heavy games do not hide the contribution of typical games. The primary model fit and calibrator use shot-observation weighting; equal-game weighting is a scoring sensitivity, not a second primary model.
- Do not interpret ordinary Bayesian posterior intervals from an independent-row likelihood as valid uncertainty here: multiple shot states within a game share one final outcome. A Bayesian hierarchical extension would need an explicit dependence model and prior sensitivity analysis.

## Remaining checks before the full model comparison

1. Obtain file-level model-version and training-window information for MoneyPuck's supplied xG estimates before making a chronological claim about xG. The currently linked 2023–2025 archives match our local xGoal values, whose AUCs align with MoneyPuck's published old-model results. Until the older model's training window is established, treat xG comparisons as exploratory and use the count-only comparison as the main result.
2. Follow up the descriptive context reliability analysis with game-cluster uncertainty estimates for a small number of pre-specified contrasts, if the observed patterns warrant it.

The logistic baseline and XGBoost comparison are implemented in the [guided logistic notebook](../notebooks/03_logistic_win_probability_baseline.ipynb) and [guided XGBoost notebook](../notebooks/04_xgboost_win_probability_comparison.ipynb). In the XGBoost validation, adding shot counts improved point estimates for log loss, Brier score, and ROC-AUC, but all paired game-bootstrap intervals for log loss and Brier score include zero. A descriptive context reliability analysis is available in the [context notebook](../notebooks/05_context_reliability_analysis.ipynb); its subgroup point estimates do not yet have game-cluster uncertainty intervals. See the [work plan](work_plan.md) for the next milestones.
