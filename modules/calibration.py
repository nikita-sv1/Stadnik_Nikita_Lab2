"""Поправка к дорогим прогнозам аренды."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import QuantileRegressor, Ridge
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.validation import check_is_fitted

from modules.data import DATE_FORMAT, chronological_folds


ADJUSTMENT_START = 40_000


def year_1900(features):
    return features[["year_built"]].eq(1900).astype(float)


class CalibratedRentRegressor(RegressorMixin, BaseEstimator):
    """Обучает поправку на ошибках внутренних хронологических фолдов."""

    def __init__(self, pipeline, by_district=False):
        self.pipeline = pipeline
        self.by_district = by_district

    def _adjustment_inputs(self, X, prediction):
        excess = np.maximum(prediction - ADJUSTMENT_START, 0)[:, None]
        excess = np.minimum(excess / 10_000, 2) if self.by_district else excess / 1000
        categories = self.encoder_.transform(X[self.columns_])
        return np.column_stack([excess, excess * categories])

    def fit(self, X, y):
        dates = pd.to_datetime(X["publication_date"], format=DATE_FORMAT)
        y = np.asarray(y)
        check_rows, check_predictions = [], []
        inner_splits = 3 if self.by_district else 2
        for fit, check in list(chronological_folds(dates, n_splits=inner_splits))[-2:]:
            inner = clone(self.pipeline).fit(X.iloc[fit], y[fit])
            check_rows.append(check)
            check_predictions.append(inner.predict(X.iloc[check]))

        rows = np.concatenate(check_rows)
        prediction = np.concatenate(check_predictions)
        held_out = X.iloc[rows]
        self.columns_ = ["renovation", "district"] if self.by_district else ["renovation"]
        self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(held_out[self.columns_])
        if self.by_district:
            adjustment = Ridge(alpha=30, fit_intercept=False)
        else:
            adjustment = QuantileRegressor(quantile=0.5, alpha=0.02, fit_intercept=False)
        residual = (y[rows] - prediction) / 1000
        self.adjustment_ = adjustment.fit(self._adjustment_inputs(held_out, prediction), residual)
        self.pipeline_ = clone(self.pipeline).fit(X, y)
        return self

    def predict(self, X):
        check_is_fitted(self, "pipeline_")
        prediction = self.pipeline_.predict(X)
        adjustment = self.adjustment_.predict(self._adjustment_inputs(X, prediction))
        return prediction + 1000 * adjustment
