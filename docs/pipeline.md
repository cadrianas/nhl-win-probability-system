# Modelling pipeline

This document maps the existing chronological logistic-regression workflow
before reusable components are extracted from the notebook. It describes
current behavior, not a proposed implementation.

Current reference: [notebook 03](../notebooks/03_logistic_win_probability_baseline.ipynb).
The [study specification](study_specification.md) defines the intended protocol.
The scope here starts with processed game states; it does not audit the full
raw-data pipeline or the XGBoost and context-analysis notebooks.

## 1. Load and check the analysis data

### Existing implementation

Notebook sections 1–3: environment setup, loading analysis columns, and
auditing coverage and labels. These steps run directly in notebook cells.

### Input

`data/processed/game_states.parquet`, generated upstream by running:

- `src/preprocessing/clean_shots.py`
- `src/preprocessing/create_game_states.py`

Generating this input is not performed inside the notebook.

### Processing

- Find the processed file relative to the current working directory or a parent.
- Read the selected analysis columns using Polars and convert to pandas.
- Cast `target_home_win` to `int8`.
- Create `score_time_interaction` as
  `score_differential * game_seconds_remaining / 3600`.
- Summarize shot-state counts, game counts, and shot-weighted home-win rates
  by season.

### Existing checks

- Game identifiers are not missing.
- After the cast, outcomes contain only 0 and 1.
- Every game has exactly one distinct outcome across its shot states.

The notebook raises `FileNotFoundError` if it cannot locate the processed file.

### Output

An in-memory pandas DataFrame named `data`, containing identifiers, the
outcome, candidate predictors, and the score–time interaction. A season-level
coverage table named `season_summary` is displayed. No file is saved.

### Boundary

The notebook assumes upstream eligibility and pre-shot timing rules have
already been applied. These checks do not verify shootout exclusion, event
ordering, or historical-feature timing. Checking outcomes after conversion
to `int8` does not validate their original values before conversion.

## 2. Define matched feature sets

### Existing implementation

Notebook section 4 defines `game_state_features` and `feature_sets` directly
in a code cell. It selects existing columns rather than calculating history.

### Input

The `data` DataFrame from step 1.

### Feature sets

| Name | Predictors | Purpose |
|---|---|---|
| `state` | 14 game-state predictors | Current-game-state baseline |
| `state_plus_shot_counts` | Baseline + cumulative home and away shots | Contribution of prior shot volume |
| `state_plus_shot_counts_xg` | Baseline + cumulative home and away shots and xG | Exploratory contribution of prior shot quality |

The baseline predictors are:

- `period`
- `period_seconds_remaining`
- `game_seconds_remaining`
- `is_playoff_game`
- `score_differential`
- `score_time_interaction`
- `home_skaters_on_ice`
- `away_skaters_on_ice`
- `home_empty_net`
- `away_empty_net`
- `strength_state`
- `is_even_strength`
- `is_power_play`
- `is_3v3`

The shot-count extension adds `cumulative_home_shots` and
`cumulative_away_shots`. The xG extension also adds `cumulative_home_xg`
and `cumulative_away_xg`.

Game identifiers, season labels, and the outcome are excluded from all
predictor lists.

### Existing checks

The cell prints each feature set's predictor count and missing columns.
Missing columns do not raise an error at this step, although loading the
explicit column list in step 1 already requires those source columns.

### Output

`feature_sets` maps comparison names to lists of 14, 16, and 18 predictors.
No separate feature matrices or files are created.

### Boundary

Cumulative shots and xG are calculated upstream. This step does not verify
exclusion of the current shot or future events. The xG comparison remains
exploratory because the supplied estimates' historical model version and
training window are unresolved.

## 3. Define chronological partitions

### Existing implementation

Notebook section 5 creates season-based Boolean masks and collects them in
`partition_masks`, directly in a code cell.

### Input

`data`, including `season` and `game_id_unique`. Season labels refer to the
starting year: 2024 means 2024–25.

### Partition definitions

| Mask | Season labels | Purpose |
|---|---|---|
| `initial_fit` | 2014–2017 | Fit candidate models |
| `tuning` | 2018–2019 | Select hyperparameters |
| `refit` | 2014–2019 | Refit selected models on both earlier partitions |
| `calibration` | 2020–2021 | Fit maps on frozen model predictions |
| `final_validation` | 2022–2023 | Evaluate after choices are fixed |
| `transfer_2024` | 2024 | Later-season transfer check |
| `transfer_2025` | 2025 | Separate later-season transfer check |

Masks use inclusive `between()` ranges or exact `eq()` matches. Refit
intentionally overlaps initial fitting and tuning. All feature sets use
the same masks.

### Existing checks

The cell displays row and unique-game counts for each mask and asserts
no row overlap for these pairs:

- Initial fit and tuning.
- Refit and calibration.
- Calibration and final validation.

### Output

Seven Boolean masks aligned with `data`, plus `partition_masks`.
No separate feature matrices or files are created.

### Boundary

Assertions check selected pairs for row overlap, not game-identifier overlap.
The code assumes each game belongs to one season. It does not assert
nonempty partitions or complete coverage of input seasons.

## 4. Build the baseline model

### Existing implementation

Notebook section 6 defines `make_preprocessor(columns)` and
`make_model(columns, regularization_strength)`.

### Input

A predictor list and logistic regression's `C` value. Smaller `C` means
stronger regularization; despite its name, `regularization_strength` is
passed directly as `C`.

### Preprocessing

| Group | Columns | Transformation |
|---|---|---|
| Score and clocks | `score_differential`, `game_seconds_remaining`, `period_seconds_remaining` | Median imputation, cubic splines with 5 knots and `include_bias=False` |
| Other numeric inputs | Interaction, playoff flag, skater counts, empty-net flags, strength indicators | Median imputation, standardization |
| Categories | `period`, `strength_state` | Most-frequent imputation, one-hot encoding |
| Selected history | Cumulative home/away shots and optionally xG | Median imputation, standardization |

`OneHotEncoder(handle_unknown="ignore")` accepts unseen categories.
`ColumnTransformer(remainder="drop")` combines configured groups and drops
other columns. The spline outputs are not standardized in this pipeline.

### Model and output

`make_model()` returns an unfitted scikit-learn Pipeline containing the
preprocessor and `LogisticRegression` with:

- `C=regularization_strength`
- `max_iter=1500`
- `solver="lbfgs"`
- `class_weight=None`
- `random_state=42`

No model parameters or preprocessing statistics are learned and no file
is saved at construction time.

### Existing checks and boundaries

The functions have no explicit input-validation checks. The three spline
columns are always required; other groups are filtered by the predictor
list. Keeping preprocessing inside the Pipeline ensures it is fitted on
the same observations as the estimator. Later code selects those observations.

## 5. Fit candidate models and select C

### Existing implementation

Notebook section 7 runs fitting and selection directly in a code cell.

### Inputs

`data`, `feature_sets`, the `initial_fit` and `tuning` masks, and
`make_model()`. Candidate values are `[0.01, 0.1, 1.0, 10.0, 100.0]`.

### Procedure and selection rule

For each feature set:

1. Select fitting data from 2014–2017 and tuning data from 2018–2019.
2. Build and fit a fresh pipeline for each candidate C on fitting data.
3. Predict home-win probabilities on tuning data.
4. Record tuning log loss and select its minimum separately for that set.

Preprocessing is learned only on fitting data. No sample weights are
supplied, so each shot state has equal weight. All three feature sets
receive the same five candidates: 15 fits in total.

Selection uses full-precision scores. For an exact tie, `idxmin()` returns
the first recorded candidate, the smaller C in the ascending candidate list.

### Outputs

- `tuning_results`: all 15 candidate-score records.
- `results_table`: those records as a DataFrame.
- `best_regularization`: feature-set names mapped to selected C values.
- `tuning_summary`: selected settings and scores, displayed rounded to
  five decimal places.

Candidate models are not collected for reuse or saved. Fresh models are
built in the next stage.

### Existing checks and boundaries

There are no explicit assertions or convergence checks. This is one
chronological fitting/tuning split, not cross-validation. Calibration,
final-validation, and transfer seasons do not participate in selection.

## 6. Refit models, calibrate, and generate predictions

### Existing implementation

Notebook section 8 defines `bounded_logit()` and runs the remaining work
directly in a code cell.

### Inputs

`data`, `feature_sets`, `best_regularization`, `make_model()`, and the
refit, calibration, final-validation, and transfer masks.

### Refit and calibrate

For each feature set:

1. Build a fresh pipeline with its selected C and fit it on 2014–2019.
   Preprocessing is learned again on this expanded fitting partition.
2. Generate raw probabilities for calibration seasons 2020–2021.
3. Fit Platt calibration using `LogisticRegression(C=1e6, max_iter=1000)`
   on predicted log-odds. `bounded_logit()` clips probabilities to
   [0.000001, 0.999999] before conversion to finite log-odds.
4. Fit `IsotonicRegression(out_of_bounds="clip")` separately on raw
   calibration probabilities.

The base pipeline stays fixed during calibration. Each feature set has
its own two maps. Platt is primary and isotonic is a sensitivity check.
Refitting and calibration use no sample weights: each shot state counts equally.

### Generate held-out predictions

Apply the frozen pipeline and both maps to `final_2022_2023`,
`transfer_2024`, and `transfer_2025`. Each record contains:

- `feature_set`
- `split`
- `game_id_unique`
- `season`
- `target_home_win`
- `probability_raw`
- `probability_platt`
- `probability_isotonic`

Outcomes are retained for evaluation but are not inputs to prediction.

### Outputs

- `models`: fitted pipelines keyed by feature set.
- `calibrators`: Platt and isotonic maps keyed by feature set.
- `probability_records`: DataFrames for each feature-set/split combination.
- `predictions`: concatenated prediction records.

All remain in memory; no files are saved at this step. The printed total
counts records across feature sets, not distinct shot events.

### Existing checks and boundaries

There are no explicit assertions or convergence checks. Final-validation
and transfer outcomes do not fit either models or calibrators. Records
retain game identifiers but no unique shot-event identifier, so there is
no explicit event key for reliable downstream joins.

## 7. Evaluate held-out probabilities

### Existing implementation

Notebook section 9 defines `score_probabilities(frame, probability_column)`
and builds tables directly in a code cell.

### Inputs

`predictions`, plus `data` and evaluation masks for coverage reporting.
Scoring requires outcomes, game identifiers, and the chosen probability column.

### Metric calculations

Probabilities are clipped to [0.000001, 0.999999] for all metrics.
Per-row losses are `-(y * log(p) + (1 - y) * log(1 - p))` and `(y - p) ** 2`.

| Metric | Calculation |
|---|---|
| `shot_weighted_log_loss` | Mean shot-state log loss |
| `shot_weighted_brier` | Mean shot-state Brier score |
| `equal_game_log_loss` | Mean of within-game mean log losses |
| `equal_game_brier` | Mean of within-game mean Brier scores |
| `shot_weighted_roc_auc` | ROC-AUC across shot states |

Lower losses are better. Higher ROC-AUC indicates better ranking, not
necessarily better calibration. Equal-game scores change scoring weights,
not model fitting. Equal-game ROC-AUC is not calculated.

### Outputs

Score each feature-set/split group for raw, Platt, and isotonic probabilities.
Three sets × three splits × three variants produce 27 records in `score_table`.

`final_scores` displays pooled final-validation Platt scores; `transfer_scores`
displays Platt scores separately for 2024–25 and 2025–26. Display values are
rounded to four decimals; stored scores retain full precision. Coverage
counts are printed. No files are saved at this step.

### Existing checks and boundaries

There are no explicit checks for missing, non-finite, or out-of-range
probabilities. Clipping does not replace validation. ROC-AUC requires
both outcome classes. These are point estimates conditional on fitted
models and maps, without intervals or reliability curves.

## 8. Inspect calibration with reliability plots

### Existing implementation

Notebook section 10 calls `calibration_curve()` and plots directly in a cell.

### Input and procedure

Filter `predictions` to `final_2022_2023`, pooling both validation seasons
into `final_predictions`. Create three panels, one per feature set, and
plot raw, Platt, and isotonic curves against the perfect-reliability diagonal.

Each call uses `n_bins=10, strategy="quantile"`. Bins aim for approximately
equal shot counts; repeated probabilities can yield fewer than ten nonempty
bins. Boundaries are calculated separately for each probability variant.

The horizontal axis is mean predicted probability; the vertical axis is
observed home-win frequency. Above the diagonal indicates underprediction
of home wins; below indicates overprediction.

### Output

An in-memory Matplotlib figure with shared axes is displayed and closed.
No figure file or bin-summary table is saved.

### Existing checks and boundaries

There are no explicit validation checks. Shot states have equal influence,
so shot-heavy games contribute more. Curves have no intervals, bin counts,
or unique-game counts. Shot states sharing a game outcome are dependent.
No transfer or context curves are produced here and no calibration map
is fitted or selected.

## 9. Estimate uncertainty in feature-set comparisons

### Existing implementation

Notebook section 11 calculates game summaries and bootstraps directly in a cell.

### Input and preparation

Use only Platt predictions for final-validation season labels 2022 and 2023.
Clip probabilities to [0.000001, 0.999999] and calculate row losses.

For each feature set, season, and game, aggregate row count, log-loss sum,
and Brier sum into `per_game_loss`. Pivot to `wide_games`, aligning feature
sets by season and game, and drop games with missing summaries for any set.
Store per-season NumPy arrays in `season_arrays`.

These summaries preserve the information needed to resample whole games
for these metrics without repeatedly copying shot rows.

### Comparisons and bootstrap procedure

Compare extended-model loss minus reference-model loss for:

- State plus shot counts versus state.
- State plus shot counts and xG versus state.
- State plus shot counts and xG versus state plus shot counts.

Negative differences favour the extended set. Use 1,000 replicates with
`np.random.default_rng(20261007)` for each comparison, weighting, and metric:

1. Sample games with replacement separately within each validation season,
   preserving that season's number of retained games.
2. Use the same sampled indices for the two compared models.
3. Calculate both scores and record their difference.

Repeatedly sampled games count repeatedly. Shot-weighted scores divide
total sampled loss by total sampled rows; equal-game scores average sampled
game means. The generator advances through the loops, so draws are paired
within a comparison but not reused across all metrics and comparisons.

### Output

`bootstrap_table` has 12 records: three comparisons × two weighting schemes
× two metrics. It contains:

- `mean_difference`: bootstrap mean difference, not the original-sample difference.
- `ci_2_5` and `ci_97_5`: percentile bounds forming a 95% bootstrap interval.
- Comparison, weighting, and metric identifiers, plus formatted display columns.

The table is displayed. No file is saved at this step.

### Existing checks and boundaries

There are no explicit assertions checking identical event coverage between
feature sets. `dropna()` silently removes incomplete game summaries.
Intervals pool the validation seasons, conditional on fixed models and maps;
neither is refitted in the bootstrap.

The code does not calculate model-fitting or selection uncertainty,
transfer-season or season-specific intervals, reliability intervals, or
ROC-AUC intervals. It applies no multiple-comparison adjustment. Supplied-xG
comparisons remain exploratory.

## 10. Save analysis outputs

### Existing implementation

Notebook section 13 writes files directly in a cell. Section 12 contains
narrative findings rather than another computational stage.

### Inputs and saved files

Use `project_root`, `score_table`, `predictions`, and `bootstrap_table`.
Write to Git-ignored `data/processed/` with `index=False`:

| File | Contents |
|---|---|
| `baseline_logistic_metrics.csv` | Metrics for every feature set, split, and probability variant |
| `baseline_logistic_predictions.parquet` | Held-out outcomes, identifiers, and all three probability variants |
| `baseline_logistic_game_bootstrap.csv` | Comparison summaries, percentile bounds, and display columns |

Saved predictions permit repeated scoring and bootstrapping without
refitting, provided downstream code explicitly loads the files. The current
notebook's evaluation cells instead consume their in-memory inputs.

### Existing behavior and checks

The directory is assumed to exist. Fixed filenames are overwritten and a
completion message is printed after all writes. There are no explicit
read-back or output-schema checks, and the three writes are not atomic as
a group.

### Reproducibility boundaries

This step does not save:

- Fitted preprocessing pipelines, base models, or calibration maps.
- Complete tuning results or selected C values as separate artifacts.
- A run configuration with feature definitions, season splits, and seeds.
- Dependency versions, source-code version, or input-data fingerprints.
- Reliability figures or bin summaries.
- Individual bootstrap replicate differences.

Predictions lack unique shot-event identifiers. Outputs use fixed filenames
rather than separate run directories. They are reusable analysis outputs,
not a complete saved training run or an inference-ready model package.

## Refactoring checklist

This is proposed work; the numbered sections above describe current behavior.
Implement and review one bounded change at a time. Preserve the agreed feature
sets and season protocol, and compare extracted components with the notebook
before replacing their cells.

- [ ] Extract chronological partitioning into a reusable function. Check required
  columns, valid season labels, nonempty partitions, one season per game,
  game separation, and the intentional refit overlap using small synthetic data.
- [ ] Extract feature definitions and model construction. Preserve predictor
  order and preprocessing settings; fail clearly for missing required inputs.
- [ ] Extract loading and validation. Validate outcomes before casting and audit
  upstream eligibility and history timing. Preserve an explicit event key through
  loading and prediction exports, verifying its uniqueness upstream.
- [ ] Extract tuning, refitting, calibration, and prediction generation. Keep
  fitting boundaries explicit and retain tuning records and selected settings.
- [ ] Extract scoring and paired bootstrap evaluation. Validate probabilities
  and matching event coverage; report original-sample differences alongside
  intervals. Keep plotting and display formatting separate from calculations.
- [ ] Save complete runs and document a runnable entry point. Include models,
  calibrators, metrics, predictions, configuration, environment and data provenance,
  and reliability outputs. Verify saved artifacts can be loaded and used again.

### First change: chronological partitioning

Extract only notebook section 5 into `src/models/partitions.py`, with a function
such as `make_partition_masks(data)` returning the seven existing masks under
their variable names. Retain `partition_masks` display labels in the notebook.

Acceptance criteria:

- All seven masks exactly match the notebook on valid input and retain its index.
- Refit equals the union of initial fitting and tuning; the six base partitions
  cover all accepted rows without sharing games.
- Missing identifiers or seasons, noninteger or unexpected season labels,
  games assigned to multiple seasons, and empty required partitions fail clearly.
- Focused synthetic checks demonstrate valid boundaries and invalid inputs.
- After Adriana implements and reviews the function, replace only the notebook's
  partition-definition code; retain its coverage display. No models need retraining
  to verify this extraction.
