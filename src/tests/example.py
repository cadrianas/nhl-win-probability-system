import pandas as pd

from src.models.partitions import make_partition_masks

example = pd.DataFrame(
    {
        "season": [
            2014, 2017, 2018, 2019, 2020,
            2021, 2022, 2023, 2024, 2025,
        ],
        "game_id_unique": [f"game_{i}" for i in range(10)],
    },
    index=range(100, 110),
)

masks = make_partition_masks(example)

expected = {
    "initial_fit": [100, 101],
    "tuning": [102, 103],
    "refit": [100, 101, 102, 103],
    "calibration": [104, 105],
    "final_validation": [106, 107],
    "transfer_2024": [108],
    "transfer_2025": [109],
}

assert set(masks) == set(expected)

for name, expected_indices in expected.items():
    mask = masks[name]

    assert mask.index.equals(example.index), name
    assert pd.api.types.is_bool_dtype(mask), name
    assert example.index[mask].tolist() == expected_indices, name

print("Valid-input checks passed.")

for column in ["season", "game_id_unique"]:
    incomplete = example.drop(columns=[column])

    try:
        make_partition_masks(incomplete)
    except ValueError as error:
        assert "Missing required columns" in str(error)
        assert column in str(error)
    else:
        raise AssertionError(
            f"Expected ValueError when {column!r} is missing."
        )

print("Missing-column checks passed.")

empty_example = example.iloc[:0].copy()

try:
    make_partition_masks(empty_example)
except ValueError as error:
    assert str(error) == "Partition input must contain at least one row."
else:
    raise AssertionError("Expected ValueError for an empty DataFrame.")

print("Empty-data check passed.")