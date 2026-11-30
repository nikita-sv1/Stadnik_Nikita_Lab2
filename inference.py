"""Оценка сохранённой модели на сырой тестовой выборке."""

import argparse
from pathlib import Path

import joblib
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from modules.data import features_and_target, read_raw_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test_path", type=Path, required=True, help="Путь к сырому тестовому CSV")
    test_path = parser.parse_args().test_path

    raw, source_lines = read_raw_csv(test_path)
    features, target = features_and_target(raw)
    model_path = Path(__file__).resolve().parent / "models" / "best_pipeline.joblib"
    prediction = joblib.load(model_path).predict(features)
    metrics = (
        f"R2={r2_score(target, prediction)}"
        f"|MAE={mean_absolute_error(target, prediction)}"
        f"|RMSE={root_mean_squared_error(target, prediction)}"
    )

    # Добавляем столбец к исходному тексту, сохраняя формат каждой строки.
    output_lines = []
    for line, value in zip(source_lines, ["predict", *map(str, prediction)], strict=True):
        body = line.rstrip(b"\r\n")
        output_lines.append(body + b"," + value.encode("ascii") + line[len(body):])

    test_path.with_name(f"{test_path.stem}_predicts.csv").write_bytes(b"".join(output_lines))
    test_path.with_name(f"{test_path.stem}_metrics.txt").write_text(metrics + "\n", encoding="utf-8")
    print(metrics)


if __name__ == "__main__":
    main()
