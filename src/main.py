import numpy as np
import pandas as pd
import utils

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


# modeling

raw_dataframe = pd.read_csv(DATA_PATH)
sorted_raw_dataframe = raw_dataframe.sort_values([STATE_COLUMN, YEAR_COLUMN]).reset_index(drop=True)

years_are_consecutive = sorted_raw_dataframe.groupby(STATE_COLUMN)[YEAR_COLUMN].agg(
    lambda years: years.diff().dropna().eq(1).all()
)
if not years_are_consecutive.all():
    raise ValueError("ARIMA positions assume consecutive yearly rows for every state.")

# ---- ARIMA forecasts (order chosen on development years only) ----
selected_order, selected_trend, arima_forecasts = utils.select_arima_forecasts(sorted_raw_dataframe)
feature_dataframe = utils.build_features(sorted_raw_dataframe, arima_forecasts)

# ---- Development / holdout split ----
holdout_start_year = feature_dataframe[YEAR_COLUMN].max() - HOLDOUT_YEARS + 1
holdout_dataframe = feature_dataframe[feature_dataframe[YEAR_COLUMN] >= holdout_start_year].reset_index(drop=True)
development_dataframe = feature_dataframe[feature_dataframe[YEAR_COLUMN] < holdout_start_year].reset_index(drop=True)
print(f"Development years: {development_dataframe[YEAR_COLUMN].min()}-{development_dataframe[YEAR_COLUMN].max()}, "
      f"holdout years: {holdout_start_year}-{feature_dataframe[YEAR_COLUMN].max()}")

splits = utils.make_time_splits(development_dataframe)

# ---- Baselines under the same CV splits ----
baseline_oof = utils.cross_validate_baselines(development_dataframe, splits)
print("\nCV baselines (RMSE / MAE):")
for baseline_name in ["global_mean", "state_mean", "persistence", "arima"]:
    utils.print_metrics(baseline_name, baseline_oof[TARGET_COLUMN], baseline_oof[baseline_name])

# ---- Ridge alpha search ----
print("\nRidge CV by alpha:")
best_alpha, best_ridge_rmse = None, np.inf
for alpha in ALPHA_GRID:
    oof = utils.cross_validate_ridge(development_dataframe, splits, alpha)
    current_rmse = utils.root_mean_squared_error_(oof[TARGET_COLUMN], oof["ridge"])
    print(f"  alpha={alpha:9.4f}  RMSE={current_rmse:.4f}")
    if current_rmse < best_ridge_rmse:
        best_alpha, best_ridge_rmse = alpha, current_rmse
print(f"\nBest alpha: {best_alpha:.4f} (CV RMSE {best_ridge_rmse:.4f})")

# ---- Out-of-fold predictions at the best alpha, and blend weights ----
oof_dataframe = utils.cross_validate_ridge(development_dataframe, splits, best_alpha)
oof_dataframe["persistence"] = oof_dataframe["target_lag_1"]
oof_dataframe["arima"] = oof_dataframe["arima_forecast"]
oof_true_values = oof_dataframe[TARGET_COLUMN].values

blend_component_sets = {
    "ridge+arima+persistence": ["ridge", "arima", "persistence"],
    "ridge+arima": ["ridge", "arima"],
}
chosen_blends = {}
print("\nBlend weights chosen on OUT-OF-FOLD predictions:")
for blend_name, component_names in blend_component_sets.items():
    component_predictions = {name: oof_dataframe[name].values for name in component_names}
    weights, blend_rmse = utils.find_best_blend_weights(component_predictions, oof_true_values, BLEND_GRID_STEPS)
    chosen_blends[blend_name] = weights
    oof_dataframe[blend_name] = utils.apply_blend(weights, component_predictions)
    print(f"  {blend_name:<26} weights={weights}  CV RMSE {blend_rmse:.4f}")

# ---- Consistency check: does the blend win in most years, or only on average? ----
by_year_columns = ["ridge", "arima", "persistence"] + list(blend_component_sets)
squared_error_table = pd.DataFrame({"year": oof_dataframe[YEAR_COLUMN]})
for column_name in by_year_columns:
    squared_error_table[column_name] = (oof_true_values - oof_dataframe[column_name].values) ** 2
print("\nOut-of-fold RMSE by year:")
print(squared_error_table.groupby("year").mean().pow(0.5).round(4).to_string())

# ---- Final holdout evaluation (touch once; weights and alpha are NOT re-tuned) ----
holdout_ridge_predictions, _ = utils.fit_and_predict_ridge(development_dataframe, holdout_dataframe, best_alpha)
holdout_components = {
    "ridge": holdout_ridge_predictions,
    "arima": holdout_dataframe["arima_forecast"].values,
    "persistence": holdout_dataframe["target_lag_1"].values,
}
holdout_true_values = holdout_dataframe[TARGET_COLUMN].values

print("\nHOLDOUT results (RMSE / MAE):")
for component_name, predictions in holdout_components.items():
    utils.print_metrics(component_name, holdout_true_values, predictions)
for blend_name, weights in chosen_blends.items():
    utils.print_metrics(blend_name, holdout_true_values, utils.apply_blend(weights, holdout_components))
for baseline_name in ["state_mean", "global_mean"]:
    utils.print_metrics(baseline_name, holdout_true_values,
                  utils.baseline_predictions(development_dataframe, holdout_dataframe)[baseline_name])

# ---- Inspect coefficients (refit on all data) ----
_, full_model = utils.fit_and_predict_ridge(feature_dataframe, feature_dataframe, best_alpha)
coefficient_table = pd.Series(
    full_model.named_steps["ridge"].coef_,
    index=full_model.named_steps["preprocessor"].get_feature_names_out(),
)
non_state_coefficients = coefficient_table[~coefficient_table.index.str.startswith(f"categorical__{STATE_COLUMN}_")]
print("\nLargest non-state coefficients:")
print(non_state_coefficients.reindex(non_state_coefficients.abs().sort_values(ascending=False).index).head(15).round(4).to_string())
