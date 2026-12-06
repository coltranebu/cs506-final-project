
import numpy as np

from src import utils


def test_target_lag_is_previous_year(feature_data):
    alabama = feature_data[
        feature_data["state"] == "Alabama"
    ].sort_values("year")

    first_row = alabama.iloc[0]

    previous_year_target = (
        8 + (first_row["year"] - 1 - 2005) * 0.1
    )

    assert np.isclose(
        first_row["target_lag_1"],
        previous_year_target
    )


def test_national_mean_is_calculated_correctly(feature_data):
    row = feature_data[
        feature_data["year"] == 2010
    ].iloc[0]

    expected_mean = (
        feature_data[
            feature_data["year"] == 2010
        ]["minimum_wage"].mean()
    )

    assert np.isclose(
        row["national_mean_minimum_wage"],
        expected_mean
    )


def test_state_demeaner_centers_features(sample_data):
    columns = utils.BASE_VARIABLES

    demeaner = utils.StateDemeaner(columns)

    demeaner.fit(sample_data)

    transformed = demeaner.transform(sample_data)

    for column in columns:
        demeaned_column = f"{column}_state_demeaned"

        state_means = transformed.groupby("state")[
            demeaned_column
        ].mean()

        assert np.allclose(state_means.values, 0)
