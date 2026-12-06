
def test_build_features_creates_expected_columns(feature_data):
    expected_columns = [
        "region_division",
        "federal_minimum_wage",
        "effective_minimum_wage",
        "minimum_wage_ratio",
        "national_mean_minimum_wage",
        "target_lag_1",
        "arima_forecast",
    ]

    for column in expected_columns:
        assert column in feature_data.columns


def test_build_features_removes_missing_lags(feature_data):
    lag_columns = [
        "unemployment_rate_lag_1",
        "unemployment_rate_lag_2",
        "hpi_lag_1",
        "hpi_lag_2",
        "target_lag_1",
    ]

    assert not feature_data[lag_columns].isna().any().any()


def test_build_features_maps_states_correctly(feature_data):
    alabama = feature_data[
        feature_data["state"] == "Alabama"
    ]

    assert (alabama["region_division"] == "East South Central").all()
