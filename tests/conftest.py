
import numpy as np
import pandas as pd
import pytest

from src import utils


@pytest.fixture
def sample_data():
    states = ["Alabama", "Alaska", "Arizona", "Arkansas"]
    years = range(2005, 2017)

    rows = []

    for state_index, state in enumerate(states):
        for year in years:
            rows.append({
                "state": state,
                "year": year,
                "minimum_wage": 5.15 + (year - 2005) * 0.15 + state_index * 0.1,
                "hpi": 100 + (year - 2005) * 5 + state_index * 3,
                "home_price": 150000 + (year - 2005) * 10000 + state_index * 5000,
                "unemployment_rate": 5 + state_index * 0.5 - (year - 2005) * 0.1,
                "gross_vacancy_rate": 8 + state_index * 0.3 + (year - 2005) * 0.1,
            })

    return pd.DataFrame(rows)


@pytest.fixture
def feature_data(sample_data):
    sorted_data = sample_data.sort_values(
        ["state", "year"]
    ).reset_index(drop=True)

    arima_forecasts = pd.Series(
        np.full(len(sorted_data), np.nan)
    )

    return utils.build_features(sorted_data, arima_forecasts)
