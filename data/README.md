# Data provenance

This project uses NHL shot data downloaded from [MoneyPuck.com’s data page](https://moneypuck.com/data.htm). Credit for the source data and supplied expected-goals (xGoal) estimates belongs to MoneyPuck.com.

MoneyPuck describes these datasets as containing saved shots on goal, missed shots, and goals; blocked shots are excluded. Variable definitions are available through the data dictionary linked on the source page.

## Local files

Raw CSV files are stored in `raw/`. Filenames use the season's starting year: `shots_2014.csv` represents 2014–2015 and `shots_2025.csv` represents 2025–2026. The local 2025–2026 file was downloaded recently and is complete. The 2026–2027 season file is not included because that season has just started.

Raw game numbers repeat across seasons, so a game must be identified by the combination of season and game number.

Exact download dates for older files have not been documented. Local coverage currently ends with the complete 2025–2026 season.

## Expected-goals provenance

The local shot files contain a `xGoal` field, which the data dictionary defines as the probability that a shot will be a goal. The CSVs do not include an xG model version or training window. MoneyPuck’s current [About page](https://www.moneypuck.com/about.htm) says its model for 2026–2027 was rebuilt using a random sample of over 289,000 shots from 2023–2024 through 2025–2026.

On 2026-10-07, I downloaded the currently linked shot archives for 2023–2024, 2024–2025, and 2025–2026 and matched their rows to the local CSVs by game ID, shot ID, time, team, and event. All rows matched, and every `xGoal` value was identical to the local copy. The local `xGoal` AUCs against the shot outcome were 0.7908, 0.7786, and 0.7775 for those seasons. These are close to MoneyPuck’s published old-model AUCs (0.790, 0.782, 0.779) and below its new-model AUCs (0.810, 0.811, 0.801). This is evidence that the currently downloadable historical files still carry the older scores; it does not identify the older model’s training window or prove that MoneyPuck used a rolling three-season window.

The xG comparison in this project is therefore exploratory and should not be presented as a test of MoneyPuck’s new model. The count-only comparison does not depend on this provenance question.

Raw and processed datasets are excluded from Git; this documentation is retained.

## Source terms

MoneyPuck's data page permits non-commercial use and ad-hoc journalistic use, requires clear attribution when presenting work using its data, and directs users to contact MoneyPuck for other purposes. Consult the [source page](https://moneypuck.com/data.htm) for the current terms. The repository's code license does not replace the source data terms.
