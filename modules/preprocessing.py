"""Общая предобработка для обучения и прогнозирования аренды."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from modules.data import (
    CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, clean_features, to_original_units, to_relative,
)


RELATIVE_COLUMNS = ["floor", "living_area", "max_tenants"]
RIDGE_IMPUTATION_FEATURES = {
    "year_built": ["floors_total", "ceiling_height"],
    "kitchen_area": ["total_area", "rooms", "floors_total", "ceiling_height"],
}


def make_imputation_model(numeric):
    inputs = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("material", OneHotEncoder(handle_unknown="ignore"), ["house_type"]),
    ])
    return make_pipeline(inputs, Ridge(alpha=1))


class RidgeImputer(TransformerMixin, BaseEstimator):
    """Заменяет базовое заполнение года и кухни прогнозами Ridge."""

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        self.columns_ = clone(self.columns).fit(X)
        self.models_ = {}
        for field, numeric in RIDGE_IMPUTATION_FEATURES.items():
            known = X[field].notna()
            if field == "kitchen_area":
                known &= X["rooms"] > 0

            values = X.loc[known, field]
            inputs = numeric + ["house_type"]
            self.models_[field] = make_imputation_model(numeric).fit(X.loc[known, inputs], values)
            if field == "year_built":
                self.year_bounds_ = (values.min(), values.max())
        return self

    def transform(self, X):
        check_is_fitted(self, "models_")
        prepared = self.columns_.transform(X)
        total = prepared["total_area"]
        kitchen_limit = (total - prepared["living_area"] + 0.2).clip(upper=total)

        for field, model in self.models_.items():
            missing = X[field].isna()
            if field == "kitchen_area":
                missing &= (X["rooms"] > 0) & (kitchen_limit > 0)
            if not missing.any():
                continue

            estimate = model.predict(X.loc[missing, model.feature_names_in_])
            if field == "year_built":
                estimate = estimate.round().clip(*self.year_bounds_)
            else:
                estimate = np.where(estimate > 0, estimate, prepared.loc[missing, field])
                estimate = np.minimum(estimate, kitchen_limit.loc[missing])
            prepared.loc[missing, field] = estimate
        return prepared


def _columns_to_scale(frame):
    return [name for name in frame if name in NUMERIC_COLUMNS or name == "missingindicator_kitchen_area"]


def make_preprocessor(scale_numeric=False, ridge_imputation=False):
    """Создаёт необученную предобработку A или B."""
    ordinary = [name for name in NUMERIC_COLUMNS if name != "kitchen_area" and name not in RELATIVE_COLUMNS]
    fill_reference = ColumnTransformer([
        ("ordinary", SimpleImputer(strategy="median"), ordinary),
        ("kitchen", SimpleImputer(strategy="median", add_indicator=True), ["kitchen_area"]),
        ("relative_candidates", "passthrough", RELATIVE_COLUMNS),
    ], verbose_feature_names_out=False)
    numeric = Pipeline([
        ("fill_reference", fill_reference),
        ("relative", FunctionTransformer(to_relative, feature_names_out="one-to-one")),
        ("fill_relative", SimpleImputer(strategy="median")),
        ("original_units", FunctionTransformer(to_original_units, feature_names_out="one-to-one")),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="не указано")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    columns = ColumnTransformer([
        ("numeric", numeric, NUMERIC_COLUMNS),
        ("categorical", categorical, CATEGORICAL_COLUMNS),
    ], verbose_feature_names_out=False).set_output(transform="pandas")

    steps = [
        ("clean", FunctionTransformer(clean_features)),
        ("columns", RidgeImputer(columns) if ridge_imputation else columns),
    ]
    if scale_numeric:
        scaler = ColumnTransformer(
            [("numeric", StandardScaler(), _columns_to_scale)],
            remainder="passthrough", verbose_feature_names_out=False,
        ).set_output(transform="pandas")
        steps.append(("scale", scaler))
    return Pipeline(steps)


def shape_rent_features(features, floor_flags=False, log_distances=False, relative_floor=False):
    """Преобразует признаки для Ridge с логарифмом цены."""
    shaped = features.copy()
    shaped["total_area"] = np.log(shaped["total_area"])
    if floor_flags:
        shaped["first_floor"] = shaped["floor"].eq(1).astype(float)
        shaped["last_floor"] = shaped["floor"].eq(shaped["floors_total"]).astype(float)
    if log_distances:
        shaped["distance_to_center_km"] = np.log1p(shaped["distance_to_center_km"])
        shaped["metro_distance_m"] = np.log1p(shaped["metro_distance_m"] / 1000)
    if relative_floor:
        position = shaped["floor"] / shaped["floors_total"].clip(lower=1)
        shaped["relative_floor"] = position
        shaped["relative_floor_squared"] = position ** 2
    return shaped
