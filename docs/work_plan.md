# NHL win probability: work plan

## Active scope

Improve the existing project to answer three questions:

1. Does shot history improve win predictions?
2. When are win probabilities least reliable?
3. How well does a model transfer to later seasons?

The [study specification](study_specification.md) defines the prediction as eventual home-team victory estimated immediately before a recorded shot. Retain this observation scheme for the current study.

## Working agreement

- Work on one bounded task at a time. Adriana implements; the assistant explains, reviews, and helps verify results.
- Reuse existing code where it meets the specification. Do not start another pipeline without a demonstrated need.
- Define inputs and checks before modelling. Keep raw data unchanged.
- Investigate data issues when they affect the active study. The EDA is a foundation, not an open-ended list of anomalies to pursue.
- Use plain language and explain hockey terms for readers outside the sport.

## 1. Review the existing prediction pipeline

Trace one game's raw shots through cleaning, outcome assignment, game-state construction, and feature engineering. Inspect cumulative and rolling calculations for inclusion of the current shot or future events. Check grouping by season and game, tied timestamps, the repeated event key, overtime, and shootout outcomes.

Review the existing season split, tuning inputs, calibration split, and probability metrics. Previously identified concerns include the unused split-season option, row-level calibration splitting, and the ECE calculation; verify their current state before changing them.

**Deliverable:** a short list of required fixes tied to the three questions, plus one manually checked event sequence.

**Done when:** we can explain each retained feature's availability and trace the outcome without using it as a predictor.

## 2. Agree on features and evaluation

Define three feature sets: current game state; state plus cumulative earlier shot counts; and those inputs plus cumulative earlier xG. Use regularized logistic regression with pre-specified nonlinear score and time terms as the interpretable baseline, then XGBoost as a flexible secondary model. Recent windows are optional, not required for the first comparison.

Use the agreed chronological protocol in the [study specification](study_specification.md): initial fit on 2014–2017, tune on 2018–2019, refit on 2014–2019, calibrate on 2020–2021, final validation on 2022–2023, and untouched transfer checks on 2024–2025 and 2025–2026. Keep whole games together and use the same eligible observations for each feature set. Choose eligibility rules and weighting of games versus shot observations before fitting.

Tune on log loss. Report log loss and Brier score as primary metrics, reliability plots for calibration, and ROC-AUC secondarily. Use Platt calibration as primary with isotonic as sensitivity, fit on 2020–2021. Use shot-observation weighting as primary and equal-game scoring as sensitivity. Estimate uncertainty with paired, game-cluster bootstrap intervals, stratifying by season when pooling; define context groups before examining final results. Report games as well as rows in each group.

**Deliverable:** agreed feature definitions and a chronological evaluation protocol.

**Done when:** all variants use comparable methods and the same eligible evaluation observations; tuning cannot use calibration, final validation, or transfer outcomes.

## 3. Make targeted fixes

Repair only the pipeline components needed for the agreed experiment. Preserve pre-shot score semantics and exclude the current shot from history. Verify supplied xG provenance; retain the count-only comparison if its use limits chronological claims.

Add small checks for event ordering, history boundaries, game separation, and metric correctness. Validate on a short hand-worked example before regenerating the full features.

**Deliverable:** reproducible feature construction and evaluation inputs.

**Done when:** later events cannot change earlier features, partitions do not share games, and the relevant checks pass.

## 4. Answer the three questions

Compare the feature sets with the same model family and comparable tuning effort. Measure differences on the same observations. Examine calibration and error by score difference, time remaining, and skater-count situation. Report later-season performance separately rather than only pooling seasons.

Estimate uncertainty accounting for repeated rows within games. Do not interpret predictive improvements as causal effects of pressure. A finding of little or no benefit from history is a valid result.

**Deliverable:** comparison tables and a small set of figures answering all three questions.

**Done when:** conclusions state effect sizes, uncertainty, and data limits rather than only naming a winning model.

## 5. Present the results

Update the README, methodology, and dashboard around verified findings. Provide reproducible commands and a concise report understandable without hockey knowledge.

For job applications, emphasize data judgement, reliable evaluation, and maintainable software. For the ETH application, emphasize a clear sports question, temporal reasoning, empirical evidence, and critical interpretation. Do not claim football transfer has been demonstrated.

**Done when:** a reader can follow and reproduce the main results and distinguish completed work from proposals.

## Next extension: Bayesian inference

After the core comparisons, assess a Bayesian logistic baseline and possible hierarchical team effects. Specify the scientific benefit, priors, dependence between snapshots, and validation before implementation. Do not treat all shot rows as independent outcome evidence when estimating posterior uncertainty.

A reduced design with one observation per game is an option for that future experiment, not an agreed change to the current study.

## Deferred work

Team competition networks, temporal_networks integration, GNNs, LSTMs, and live data infrastructure are outside the current milestones. Keep [the network exercise](../notebooks/02_team_competition_network.ipynb) as optional learning material.

## Immediate next task

Review the descriptive context results in the [context reliability notebook](../notebooks/05_context_reliability_analysis.ipynb). If a pattern is consequential, pre-specify a small set of context contrasts and estimate paired uncertainty by resampling whole games within season. Keep supplied xG exploratory until its file-level model version and training window are confirmed; see the [data provenance notes](../data/README.md).
