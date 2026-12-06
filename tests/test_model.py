
import numpy as np

from src import utils


def test_ridge_model_produces_valid_predictions(feature_data):
    train_data = feature_data[
        feature_data["year"] <= 2012
    ]

    test_data = feature_data[
        feature_data["year"] > 2012
    ]

    predictions, model = utils.fit_and_predict_ridge(
        train_data,
        test_data,
        alpha=1.0
    )

    assert len(predictions) == len(test_data)
    assert np.isfinite(predictions).all()


def test_evaluation_metrics():
    actual = np.array([5.0, 10.0, 15.0])
    predicted = np.array([6.0, 9.0, 14.0])

    rmse = utils.root_mean_squared_error_(
        actual,
        predicted
    )

    assert np.isclose(rmse, np.sqrt(1.0))

