from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit


DATE_FORMAT = "%m/%d/%Y"
TRAIN_END = pd.Timestamp("2026-10-07")
VALIDATION_END = pd.Timestamp("2026-10-19")


def read_raw_csv(path):
    raw = pd.read_csv(path, encoding="utf-8-sig", sep=",", dtype=str, keep_default_na=False)
    source_lines = Path(path).read_bytes().splitlines(keepends=True)
    assert len(source_lines) == len(raw) + 1
    return raw, source_lines


def eligible_rows(raw):
    unique = raw.drop_duplicates()
    eligible = unique.loc[unique["rent_rub"].ne("")].copy()
    dates = pd.to_datetime(eligible["publication_date"], format=DATE_FORMAT)
    assert eligible["listing_id"].is_unique
    assert dates.notna().all()
    return eligible, dates, len(raw) - len(unique), len(unique) - len(eligible)


def split_by_date(dates):
    return {
        "train": dates.index[dates <= TRAIN_END],
        "validation": dates.index[dates.between(TRAIN_END, VALIDATION_END, inclusive="right")],
        "test": dates.index[dates > VALIDATION_END],
    }


def load_train_validation(path):
    raw, _ = read_raw_csv(path)
    eligible, dates, _, _ = eligible_rows(raw)
    rows = split_by_date(dates)
    train = eligible.loc[rows["train"]]
    return train, eligible.loc[rows["validation"]], dates.loc[train.index]


def features_and_target(rows):
    return rows.drop(columns="rent_rub"), pd.to_numeric(rows["rent_rub"])


def chronological_folds(dates, n_splits=3):
    """Делит календарные дни и возвращает позиции строк в исходном порядке."""
    days = pd.Index(dates.unique()).sort_values()
    for earlier, later in TimeSeriesSplit(n_splits=n_splits).split(days):
        fit = np.flatnonzero(dates.isin(days[earlier]))
        check = np.flatnonzero(dates.isin(days[later]))
        yield fit, check


NUMERIC_COLUMNS = [
    "year_built", "floors_total", "floor", "elevator", "rooms", "total_area",
    "living_area", "kitchen_area", "ceiling_height", "appliances", "balcony",
    "metro_distance_m", "distance_to_center_km", "pets_allowed", "description_length",
    "photos_count", "max_tenants",
]
CATEGORICAL_COLUMNS = ["district", "house_type", "renovation", "furniture", "parking", "seller_type"]

HOUSE_TYPE_ALIASES = {
    "панель": "панельный",
    "панельн.": "панельный",
    "панельный дом": "панельный",
    "кирпич": "кирпичный",
    "кирпичный дом": "кирпичный",
    "монолит": "монолитный",
    "монолитный дом": "монолитный",
    "блочн.": "блочный",
    "блочный дом": "блочный",
    "дерево": "деревянный",
    "деревянный дом": "деревянный",
}


def clean_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Привести типы и исправить значения по правилам для одной строки."""
    clean = raw[NUMERIC_COLUMNS + CATEGORICAL_COLUMNS].replace(r"^\s*$", np.nan, regex=True)
    numeric = clean[NUMERIC_COLUMNS].apply(pd.to_numeric, errors="coerce").astype(float)
    clean[NUMERIC_COLUMNS] = numeric.replace([np.inf, -np.inf], np.nan)
    clean[CATEGORICAL_COLUMNS] = clean[CATEGORICAL_COLUMNS].astype("str")

    center = clean["distance_to_center_km"]
    clean["distance_to_center_km"] = center.mask(center > 100, center / 1000)
    clean["floor"] = clean["floor"].mask(clean["floor"] > clean["floors_total"])

    area_columns = ["living_area", "kitchen_area"]
    total_area = clean["total_area"]
    for column in area_columns:
        clean[column] = clean[column].mask(clean[column] > total_area)
    excess_area = (clean["living_area"] + clean["kitchen_area"] - total_area).round(10)
    clean.loc[excess_area > 0.2, area_columns] = np.nan

    material = clean["house_type"].str.strip().str.lower()
    clean["house_type"] = material.replace(HOUSE_TYPE_ALIASES)
    return clean


def to_relative(values: pd.DataFrame) -> pd.DataFrame:
    relative = values.copy()
    relative["floor"] /= relative["floors_total"].clip(lower=1)
    relative["living_area"] /= relative["total_area"].where(relative["total_area"] > 0, 1)
    relative["max_tenants"] -= relative["rooms"]
    return relative


def to_original_units(values: pd.DataFrame) -> pd.DataFrame:
    original = values.copy()
    original["floor"] = (original["floor"] * original["floors_total"].clip(lower=1)).round().clip(lower=1)
    original["living_area"] *= original["total_area"].where(original["total_area"] > 0, 1)
    original["living_area"] = original["living_area"].round(10)
    original["max_tenants"] += original["rooms"]
    return original
