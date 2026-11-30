"""Поправка к дорогим прогнозам аренды по типу ремонта."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import QuantileRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.validation import check_is_fitted

from modules.data import DATE_FORMAT, chronological_folds


ADJUSTMENT_START = 40_000


class CalibratedRentRegressor(RegressorMixin, BaseEstimator):
    """Обучает поправку на ошибках внутренних хронологических фолдов."""

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def _adjustment_inputs(self, X, prediction):
        excess = np.maximum(prediction / 1000 - ADJUSTMENT_START / 1000, 0).reshape(-1, 1)
        renovation = self.renovation_encoder_.transform(X[["renovation"]])
        return np.column_stack([excess, excess * renovation])

    def fit(self, X, y):
        dates = pd.to_datetime(X["publication_date"], format=DATE_FORMAT)
        y = np.asarray(y)
        check_rows, check_predictions = [], []
        for fit, check in chronological_folds(dates, n_splits=2):
            inner = clone(self.pipeline).fit(X.iloc[fit], y[fit])
            check_rows.append(check)
            check_predictions.append(inner.predict(X.iloc[check]))

        rows = np.concatenate(check_rows)
        prediction = np.concatenate(check_predictions)
        held_out = X.iloc[rows]
        self.renovation_encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(
            held_out[["renovation"]],
        )
        self.adjustment_ = QuantileRegressor(quantile=0.5, alpha=0.02, fit_intercept=False).fit(
            self._adjustment_inputs(held_out, prediction), (y[rows] - prediction) / 1000,
        )
        self.pipeline_ = clone(self.pipeline).fit(X, y)
        return self

    def predict(self, X):
        check_is_fitted(self, "pipeline_")
        prediction = self.pipeline_.predict(X)
        adjustment = self.adjustment_.predict(self._adjustment_inputs(X, prediction))
        return prediction + 1000 * adjustment
