import warnings
from itertools import product

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from statsmodels.tsa.arima.model import ARIMA


# constants

DATA_PATH = "../data/processed/fulldata.csv"

STATE_COLUMN = "state"
YEAR_COLUMN = "year"
TARGET_COLUMN = "gross_vacancy_rate"
MINIMUM_WAGE_COLUMN = "minimum_wage"
UNEMPLOYMENT_COLUMN = "unemployment_rate"
HOME_PRICE_COLUMN = "hpi"                 

USE_LAGGED_TARGET = True                  
PREDICT_CHANGE = False                    
USE_ARIMA_AS_FEATURE = False              

HOLDOUT_YEARS = 3
FIRST_VALIDATION_YEAR = 2015              
VALIDATION_WINDOW_YEARS = 2
ALPHA_GRID = np.logspace(-2, 3, 16)
BLEND_GRID_STEPS = 20                     

AUTO_SELECT_ARIMA_ORDER = True            
ARIMA_ORDER = (0, 1, 1)                   
ARIMA_TREND = "n"                         
ARIMA_MINIMUM_HISTORY_YEARS = 8           
ARIMA_CANDIDATE_SPECIFICATIONS = [
    ((0, 1, 1), "n"), ((1, 1, 0), "n"), ((1, 1, 1), "n"),
    ((1, 0, 0), "c"), ((1, 0, 1), "c"),
]

if PREDICT_CHANGE and not USE_LAGGED_TARGET:
    raise ValueError("PREDICT_CHANGE needs the lagged target; set USE_LAGGED_TARGET = True.")
if USE_ARIMA_AS_FEATURE and not USE_LAGGED_TARGET:
    raise ValueError("The ARIMA feature is defined relative to target_lag_1; set USE_LAGGED_TARGET = True.")

FEDERAL_MINIMUM_WAGE_BY_YEAR = {2005: 5.15, 2006: 5.15, 2007: 5.85, 2008: 6.55}
FEDERAL_MINIMUM_WAGE_BY_YEAR.update({year: 7.25 for year in range(2009, 2031)})

CENSUS_DIVISIONS = {
    "New England": ["Connecticut", "Maine", "Massachusetts", "New Hampshire", "Rhode Island", "Vermont"],
    "Middle Atlantic": ["New Jersey", "New York", "Pennsylvania"],
    "East North Central": ["Illinois", "Indiana", "Michigan", "Ohio", "Wisconsin"],
    "West North Central": ["Iowa", "Kansas", "Minnesota", "Missouri", "Nebraska", "North Dakota", "South Dakota"],
    "South Atlantic": ["Delaware", "District of Columbia", "Florida", "Georgia", "Maryland",
                       "North Carolina", "South Carolina", "Virginia", "West Virginia"],
    "East South Central": ["Alabama", "Kentucky", "Mississippi", "Tennessee"],
    "West South Central": ["Arkansas", "Louisiana", "Oklahoma", "Texas"],
    "Mountain": ["Arizona", "Colorado", "Idaho", "Montana", "Nevada", "New Mexico", "Utah", "Wyoming"],
    "Pacific": ["Alaska", "California", "Hawaii", "Oregon", "Washington"],
}
STATE_TO_DIVISION = {
    state_name: division_name
    for division_name, state_names in CENSUS_DIVISIONS.items()
    for state_name in state_names
}

BASE_VARIABLES = [UNEMPLOYMENT_COLUMN, HOME_PRICE_COLUMN, MINIMUM_WAGE_COLUMN, "home_price"]
DEMEANED_COLUMNS = [f"{name}_state_demeaned" for name in BASE_VARIABLES]


# arima helper methods

def one_step_ahead_arima_forecasts(series_values, order, trend, minimum_history):
    forecasts = np.full(len(series_values), np.nan)
    for target_position in range(minimum_history, len(series_values)):
        history = series_values[:target_position]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fitted_arima = ARIMA(history, order=order, trend=trend).fit()
            forecasts[target_position] = fitted_arima.forecast(steps=1)[0]
        except Exception:
            forecasts[target_position] = history[-1]   # fall back to persistence if the fit fails
    return forecasts


def compute_arima_forecast_column(sorted_dataframe, order, trend):
    forecasts = pd.Series(np.nan, index=sorted_dataframe.index)
    for _, state_rows in sorted_dataframe.groupby(STATE_COLUMN):
        forecasts.loc[state_rows.index] = one_step_ahead_arima_forecasts(
            state_rows[TARGET_COLUMN].values, order, trend, ARIMA_MINIMUM_HISTORY_YEARS
        )
    return forecasts


def select_arima_forecasts(sorted_dataframe):
    """Pick the ARIMA spec using development years only; returns (order, trend, forecast column)."""
    if not AUTO_SELECT_ARIMA_ORDER:
        print(f"Using fixed ARIMA{ARIMA_ORDER} trend={ARIMA_TREND}")
        return ARIMA_ORDER, ARIMA_TREND, compute_arima_forecast_column(sorted_dataframe, ARIMA_ORDER, ARIMA_TREND)

    last_development_year = sorted_dataframe[YEAR_COLUMN].max() - HOLDOUT_YEARS
    persistence = sorted_dataframe.groupby(STATE_COLUMN)[TARGET_COLUMN].shift(1)
    scoring_year_mask = sorted_dataframe[YEAR_COLUMN].between(FIRST_VALIDATION_YEAR, last_development_year)

    best_order, best_trend, best_forecasts, best_rmse = None, None, None, np.inf
    print("ARIMA order selection (development years only):")
    for order, trend in ARIMA_CANDIDATE_SPECIFICATIONS:
        forecasts = compute_arima_forecast_column(sorted_dataframe, order, trend)
        scoring_mask = scoring_year_mask & forecasts.notna() & persistence.notna()
        true_values = sorted_dataframe.loc[scoring_mask, TARGET_COLUMN]
        arima_rmse = np.sqrt(np.mean((true_values - forecasts[scoring_mask]) ** 2))
        persistence_rmse = np.sqrt(np.mean((true_values - persistence[scoring_mask]) ** 2))
        print(f"  ARIMA{order} trend={trend}: RMSE {arima_rmse:.4f}  (persistence {persistence_rmse:.4f})")
        if arima_rmse < best_rmse:
            best_order, best_trend, best_forecasts, best_rmse = order, trend, forecasts, arima_rmse
    print(f"Selected ARIMA{best_order} trend={best_trend}\n")
    return best_order, best_trend, best_forecasts


# feature engineering

def build_features(sorted_dataframe, arima_forecasts):
    dataframe = sorted_dataframe.copy()

    dataframe["region_division"] = dataframe[STATE_COLUMN].map(STATE_TO_DIVISION)
    unmapped_states = dataframe.loc[dataframe["region_division"].isna(), STATE_COLUMN].unique()
    if len(unmapped_states) > 0:
        raise ValueError(f"States missing from region mapping: {unmapped_states}")

    # Relative minimum wage (state minimum vs federal floor)
    dataframe["federal_minimum_wage"] = dataframe[YEAR_COLUMN].map(FEDERAL_MINIMUM_WAGE_BY_YEAR)
    dataframe["effective_minimum_wage"] = np.maximum(dataframe[MINIMUM_WAGE_COLUMN], dataframe["federal_minimum_wage"])
    dataframe["minimum_wage_ratio"] = dataframe["effective_minimum_wage"] / dataframe["federal_minimum_wage"]

    # Year-level national context (predictors only, no target information)
    for column_name in BASE_VARIABLES:
        dataframe[f"national_mean_{column_name}"] = dataframe.groupby(YEAR_COLUMN)[column_name].transform("mean")
    dataframe["home_price_relative_to_national"] = dataframe[HOME_PRICE_COLUMN] / dataframe[f"national_mean_{HOME_PRICE_COLUMN}"]
    dataframe["unemployment_minus_national"] = (
        dataframe[UNEMPLOYMENT_COLUMN] - dataframe[f"national_mean_{UNEMPLOYMENT_COLUMN}"]
    )

    # Within-state changes and lags of predictors
    state_groups = dataframe.groupby(STATE_COLUMN)
    for column_name in BASE_VARIABLES:
        previous_value = state_groups[column_name].shift(1)
        dataframe[f"{column_name}_diff"] = dataframe[column_name] - previous_value
        dataframe[f"{column_name}_pct_change"] = dataframe[column_name] / previous_value - 1
        for lag in (1, 2):
            dataframe[f"{column_name}_lag_{lag}"] = state_groups[column_name].shift(lag)
    dataframe["home_price_growth_log"] = (
        np.log(dataframe[HOME_PRICE_COLUMN]) - np.log(state_groups[HOME_PRICE_COLUMN].shift(1))
    )

    # Target history and ARIMA (all use only PAST years)
    dataframe["target_lag_1"] = state_groups[TARGET_COLUMN].shift(1)
    dataframe["arima_forecast"] = arima_forecasts.values
    # Rows without enough history for ARIMA fall back to persistence, i.e. a "no change" signal
    dataframe["arima_forecast"] = dataframe["arima_forecast"].fillna(dataframe["target_lag_1"])
    dataframe["arima_forecast_minus_lag"] = dataframe["arima_forecast"] - dataframe["target_lag_1"]

    # Drop the first two years per state, where lags are undefined
    required_columns = [c for c in dataframe.columns if c.endswith(("_lag_1", "_lag_2", "_diff", "_pct_change"))]
    required_columns += ["home_price_growth_log"]
    rows_before = len(dataframe)
    dataframe = dataframe.dropna(subset=required_columns).reset_index(drop=True)
    print(f"Dropped {rows_before - len(dataframe)} rows with undefined lags; {len(dataframe)} remain.")
    return dataframe


def get_feature_columns():
    numeric_columns = list(BASE_VARIABLES) + [
        "home_price_relative_to_national", "unemployment_minus_national", "home_price_growth_log",
    ]
    numeric_columns += [f"national_mean_{name}" for name in BASE_VARIABLES]
    for column_name in BASE_VARIABLES:
        numeric_columns += [f"{column_name}_diff", f"{column_name}_pct_change",
                            f"{column_name}_lag_1", f"{column_name}_lag_2"]
    numeric_columns += DEMEANED_COLUMNS
    if USE_LAGGED_TARGET:
        numeric_columns.append("target_lag_1")
    if USE_ARIMA_AS_FEATURE:
        numeric_columns.append("arima_forecast_minus_lag")
    categorical_columns = [STATE_COLUMN, "region_division"]
    return numeric_columns, categorical_columns


# ridge pipeline

class StateDemeaner(BaseEstimator, TransformerMixin):
    def __init__(self, columns_to_demean, state_column=STATE_COLUMN):
        self.columns_to_demean = columns_to_demean
        self.state_column = state_column

    def fit(self, features, target=None):
        self.state_means_ = features.groupby(self.state_column)[self.columns_to_demean].mean()
        self.global_means_ = features[self.columns_to_demean].mean()
        return self

    def transform(self, features):
        features = features.copy()
        state_means = self.state_means_.reindex(features[self.state_column].values).values
        state_means = np.where(np.isnan(state_means), self.global_means_.values, state_means)
        for column_index, column_name in enumerate(self.columns_to_demean):
            features[f"{column_name}_state_demeaned"] = features[column_name].values - state_means[:, column_index]
        return features


def build_ridge_model(alpha):
    numeric_columns, categorical_columns = get_feature_columns()
    preprocessor = ColumnTransformer([
        ("numeric", StandardScaler(), numeric_columns),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
        ("year_trend", SplineTransformer(n_knots=5, degree=3, extrapolation="constant"), [YEAR_COLUMN]),
    ])
    return Pipeline([
        ("state_demeaner", StateDemeaner(BASE_VARIABLES)),
        ("preprocessor", preprocessor),
        ("ridge", Ridge(alpha=alpha)),
    ])


def fit_and_predict_ridge(train_dataframe, valid_dataframe, alpha):
    model = build_ridge_model(alpha)
    train_target = train_dataframe[TARGET_COLUMN].values
    if PREDICT_CHANGE:
        train_target = train_target - train_dataframe["target_lag_1"].values
    model.fit(train_dataframe, train_target)
    predictions = model.predict(valid_dataframe)
    if PREDICT_CHANGE:
        predictions = predictions + valid_dataframe["target_lag_1"].values
    return predictions, model


# validation methods

def make_time_splits(development_dataframe):
    splits = []
    last_year = development_dataframe[YEAR_COLUMN].max()
    window_start = FIRST_VALIDATION_YEAR
    while window_start <= last_year:
        window_end = min(window_start + VALIDATION_WINDOW_YEARS - 1, last_year)
        train_positions = np.where(development_dataframe[YEAR_COLUMN] < window_start)[0]
        valid_positions = np.where(development_dataframe[YEAR_COLUMN].between(window_start, window_end))[0]
        splits.append((train_positions, valid_positions))
        window_start += VALIDATION_WINDOW_YEARS
    return splits


def root_mean_squared_error_(true_values, predicted_values):
    return np.sqrt(mean_squared_error(true_values, predicted_values))


def baseline_predictions(train_dataframe, valid_dataframe):
    state_means = train_dataframe.groupby(STATE_COLUMN)[TARGET_COLUMN].mean()
    global_mean = train_dataframe[TARGET_COLUMN].mean()
    return {
        "global_mean": np.full(len(valid_dataframe), global_mean),
        "state_mean": valid_dataframe[STATE_COLUMN].map(state_means).fillna(global_mean).values,
        "persistence": valid_dataframe["target_lag_1"].values,
        "arima": valid_dataframe["arima_forecast"].values,
    }


def cross_validate_ridge(development_dataframe, splits, alpha):
    """Returns the out-of-fold validation rows with a 'ridge' prediction column."""
    pieces = []
    for train_positions, valid_positions in splits:
        train_dataframe = development_dataframe.iloc[train_positions]
        valid_dataframe = development_dataframe.iloc[valid_positions].copy()
        valid_dataframe["ridge"], _ = fit_and_predict_ridge(train_dataframe, valid_dataframe, alpha)
        pieces.append(valid_dataframe)
    return pd.concat(pieces, ignore_index=True)


def cross_validate_baselines(development_dataframe, splits):
    pieces = []
    for train_positions, valid_positions in splits:
        train_dataframe = development_dataframe.iloc[train_positions]
        valid_dataframe = development_dataframe.iloc[valid_positions].copy()
        for baseline_name, predictions in baseline_predictions(train_dataframe, valid_dataframe).items():
            valid_dataframe[baseline_name] = predictions
        pieces.append(valid_dataframe)
    return pd.concat(pieces, ignore_index=True)


def find_best_blend_weights(component_predictions, true_values, grid_steps):
    component_names = list(component_predictions)
    best_weights, best_rmse = None, np.inf
    for step_counts in product(range(grid_steps + 1), repeat=len(component_names)):
        if sum(step_counts) != grid_steps:
            continue
        weights = {name: count / grid_steps for name, count in zip(component_names, step_counts)}
        blended = sum(weights[name] * component_predictions[name] for name in component_names)
        current_rmse = root_mean_squared_error_(true_values, blended)
        if current_rmse < best_rmse:
            best_weights, best_rmse = weights, current_rmse
    return best_weights, best_rmse


def apply_blend(weights, component_predictions):
    return sum(weights[name] * component_predictions[name] for name in weights)


def print_metrics(label, true_values, predicted_values):
    print(f"  {label:<24} {root_mean_squared_error_(true_values, predicted_values):.4f} / "
          f"{mean_absolute_error(true_values, predicted_values):.4f}")
