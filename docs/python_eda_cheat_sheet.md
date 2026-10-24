# Python and pandas: EDA cheat sheet

Examples from [the NHL EDA notebook](../notebooks/01_raw_data_eda.ipynb). They assume the setup cell has run and `shots` contains the raw shot data.

## Objects and notation

| Term | Meaning | Example |
|---|---|---|
| DataFrame | A table with rows and columns | `shots` |
| Series | A single labelled column or sequence | `shots["event"]` |
| Function | Called directly or through a module | `print(...)`, `pd.read_csv(...)` |
| Method | A function attached to an object | `shots.head()` |
| Attribute | Information accessed without parentheses | `shots.shape`, `shots.dtypes` |
| Indexer | Selects data using square brackets | `shots.loc[mask, columns]` |

`=` assigns a value. `==` compares values. `pd` is the alias created by `import pandas as pd`.

## Load and inspect

| Code | What it does |
|---|---|
| `pd.read_csv(raw_file)` | Reads a CSV into a DataFrame |
| `shots.shape` | Returns `(number_of_rows, number_of_columns)` |
| `shots.head()` | Returns the first five rows |
| `shots.head(10)` | Returns the first ten rows |
| `shots.columns` | Lists the column labels |
| `shots.dtypes` | Shows the data type of each column |
| `shots.info(verbose=True, show_counts=True)` | Prints every column's type and non-null count, plus a table summary |

```python
shots = pd.read_csv(raw_file)
shots.head()
```

`head()` shows values; `info()` describes the table. `info()` prints its own output and returns `None`, so it does not need `print()` around it.

## Missing values

| Code | What it does |
|---|---|
| `shots.isna()` | Marks missing cells as `True` and other cells as `False` |
| `shots.isna().sum()` | Counts missing cells in each column |
| `shots.isna().mean() * 100` | Calculates the percentage missing in each column |
| `shots["shooterLeftRight"].dropna()` | Returns that Series without missing entries |

For these calculations, `True` contributes 1 and `False` contributes 0. On a DataFrame, `sum()` and `mean()` operate down each column by default.

```python
missing_summary = pd.DataFrame({
    "missing_count": shots.isna().sum(),
    "missing_percent": shots.isna().mean() * 100,
})
```

`pd.DataFrame({...})` constructs a table. The dictionary keys become column names; these Series align by their index, which contains the original field names.

**Limit:** `isna()` does not flag numeric placeholders such as player ID `0` or time-on-ice value `999`.

## Select columns and filter rows

```python
# One column: returns a Series.
shots["event"]

# Several columns: returns a DataFrame.
shots[["game_id", "event"]]

# A mask is a Series of True/False values, one per row.
mask = shots["goalieNameForShot"].isna()

# Select matching rows and two columns.
shots.loc[mask, ["game_id", "goalieIdForShot"]]
```

| Expression | Meaning |
|---|---|
| `column.eq(0)` | Equal to 0; equivalent to `column == 0` |
| `column.ne(0)` | Not equal to 0; equivalent to `column != 0` |
| `column > 0` | Greater than 0 |
| `condition_a & condition_b` | Both conditions must hold |
| `condition_a \| condition_b` | At least one condition must hold |
| `~condition` | Reverses True and False |

```python
missing_goalie_not_empty = (
    shots["goalieNameForShot"].isna()
    & shots["shotOnEmptyNet"].eq(0)
)
```

Use `&` and `|` for pandas masks, rather than Python's `and` and `or`. Put each comparison in parentheses when combining comparisons: `(shots["period"] == 3) & (shots["goal"] == 1)`.

## Count and sort

| Code | What it does |
|---|---|
| `shots["shotType"].value_counts(dropna=False)` | Counts each shot type, including missing values |
| `column.unique()` | Returns the distinct values |
| `column.nunique()` | Counts distinct non-missing values by default |
| `table.sort_values("missing_count", ascending=False)` | Sorts rows by a column, largest first |
| `series.sort_values(ascending=False)` | Sorts a Series by its values |
| `series.sort_index()` | Sorts by index labels instead of values |
| `table.round(2)` | Returns numeric values rounded to two decimal places |

On a DataFrame, `value_counts()` counts distinct combinations of the selected columns:

```python
shots[["shooterPlayerId", "shooterName"]].value_counts().head(10)
```

These are row counts per player ID/name pair, not counts of unique players. By default, combinations containing missing values are excluded.

## Cross-tabulations

```python
pd.crosstab(
    shots["goalieNameForShot"].isna(),
    shots["shotOnEmptyNet"],
    rownames=["goalie_name_missing"],
    colnames=["shot_on_empty_net"],
    margins=True,
)
```

`pd.crosstab()` counts combinations of two variables. `rownames` and `colnames` label the axes; `margins=True` adds totals.

To compare percentages within event types:

```python
pd.crosstab(
    shots["event"],
    shots["shotType"].isna(),
    normalize="index",
).rename(
    columns={False: "recorded_percent", True: "missing_percent"}
).mul(100).round(2)
```

- `normalize="index"` makes each row sum to 1.
- `rename(columns={...})` changes column labels.
- `mul(100)` multiplies values by 100, converting proportions to percentages.

## Group and summarize

```python
identified_shooters = shots.loc[shots["shooterPlayerId"].ne(0)]

handedness_by_player = (
    identified_shooters
    .groupby(["shooterPlayerId", "shooterName"])
    .agg(
        total_shots=("shooterLeftRight", "size"),
        missing_handedness=(
            "shooterLeftRight",
            lambda column: column.isna().sum(),
        ),
    )
)
```

`groupby()` forms groups with matching keys. `agg()` calculates summaries for each group. Each named aggregation has the form:

```python
output_name=("input_column", calculation)
```

| Calculation | Meaning |
|---|---|
| `"size"` | Number of rows, including missing values |
| `"count"` | Number of non-missing values |
| `"nunique"` | Number of distinct non-missing values |
| `lambda column: column.isna().sum()` | Number of missing values |

**Use `size` for total shots.** Using `count` on handedness would exclude shots missing handedness from the denominator.

`lambda` defines a short function. Here it receives one group's column and returns its missing count. The equivalent regular function is:

```python
def count_missing(column):
    return column.isna().sum()
```

Another expression used in the notebook:

```python
lambda column: sorted(column.dropna().unique())
```

This removes missing values, obtains distinct values, and sorts them into a Python list. Grouping by both ID and name creates a two-level index; grouping by ID alone combines rows under that ID regardless of name spelling.

## Add a calculated column

```python
handedness_by_player["missing_percent"] = (
    100
    * handedness_by_player["missing_handedness"]
    / handedness_by_player["total_shots"]
)
```

Calculations apply element by element, aligning Series by their index. Assignment adds or replaces the named column.

## Display results in Jupyter

```python
# Rich table display when this is the cell's last expression.
missing_summary.round(2)

# Plain-text output with all rows and columns by default.
print(missing_summary.round(2).to_string())
```

Jupyter automatically displays the last expression in a cell. `print()` works anywhere in a cell; it produces text rather than a formatted table. There is no need to calculate the same table twice to display it.

Chained methods run from left to right:

```python
missing_summary.sort_values(
    "missing_count", ascending=False
).head(10).round(2)
```

This sorts the rows, selects the first ten, then rounds the values. These methods return results without changing `missing_summary` unless you assign the result back or explicitly request an in-place operation where supported.

## Paths in the setup cell

| Expression | Meaning |
|---|---|
| `Path.cwd()` | Current working directory |
| `path.resolve()` | Resolves a path to an absolute path |
| `path.parents` | Parent directories, from nearest outward |
| `path / "data" / "raw"` | Joins path components; `/` is a path operator here |
| `path.is_file()` | Checks whether the path points to a file |
| `next(iterator, None)` | Takes the first item, or returns `None` if there are none |
| `raise FileNotFoundError("message")` | Stops execution with a file-not-found error |

The setup cell searches the current directory and its parents for `data/raw/shots_2024.csv`. The expression `(directory for directory in ... if ...)` supplies matching directories one at a time. In `(current_directory, *current_directory.parents)`, `*` expands the parents into the tuple. `next(..., None)` selects the first match; `is None` checks whether no match was found.

## Checks to remember

- No nulls does not mean no missing information: inspect documented placeholders.
- Shot counts are not player counts or game counts.
- Use `(season, game_id)` to identify games across seasons.
- Consistent values can still be wrong; compare them with the dictionary and context.
- Keep raw values unchanged while investigating a data issue.
