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

### Phase 7: Interactive Dashboard
Interactive visualization of win probability and feature importance (SHAP).
- `streamlit run src/dashboard/streamlit_app.py`

## Path Management

This project uses a centralized path management system in `src/utils/paths.py`. Always import paths from this module to ensure the project remains portable:

```python
from src.utils.paths import DATA_PROCESSED, RESULTS_MODELS, ensure_directories

ensure_directories()  # Call at the start of scripts
```

*The project is being revised according to the study specification and work plan. LSTM models and workflow automation are not current milestones.*

*Note: Google Jules was used in this project*
