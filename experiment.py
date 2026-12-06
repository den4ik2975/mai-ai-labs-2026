"""Загрузка данных, предобработка и оценка моделей для всех 5 лабораторных."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
SEED = 42

# в исходной траектории 45 кадров; берем каждый четвертый, чтобы сохранить форму движения
# и сократить число сильно скоррелированных соседних координат
MOTION_FRAMES = range(0, 45, 4)
MOTION_SOURCE_COLUMNS = [2 * frame + axis for frame in MOTION_FRAMES for axis in (0, 1)]
MOTION_COLUMNS = [f"{axis}_{frame + 1:02d}" for frame in MOTION_FRAMES for axis in ("x", "y")]
MOTION_TARGET = "gesture"

ABSENCE_NUMBERS = ["Transportation expense", "Distance from Residence to Work", "Service time", "Age"]
ABSENCE_CATEGORIES = ["Reason for absence", "Month of absence", "Day of the week", "Education"]
ABSENCE_FEATURES = [*ABSENCE_NUMBERS, *ABSENCE_CATEGORIES]
ABSENCE_TARGET = "Absenteeism time in hours"


def load_data(task):
    """Загружает данные и возвращает обучающую часть, тест и фолды."""
    if task == "classification":
        frame = pd.read_csv(
            ROOT / "data/movement_libras.data", header=None,
            usecols=[*MOTION_SOURCE_COLUMNS, 90],
        )
        frame.columns = [*MOTION_COLUMNS, MOTION_TARGET]
        # одинаковые траектории одного класса оставляем в одном экземпляре до разбиения
        frame = frame.drop_duplicates()
        features = frame[MOTION_COLUMNS]
        target = frame[MOTION_TARGET]
        x_train, x_test, y_train, y_test = train_test_split(
            features, target, test_size=0.20, random_state=SEED, stratify=target,
        )
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        folds = list(splitter.split(x_train, y_train))
    elif task == "regression":
        frame = pd.read_csv(
            ROOT / "data/Absenteeism_at_work.csv", sep=";",
            usecols=["ID", *ABSENCE_FEATURES, ABSENCE_TARGET],
        )
        # оцениваем часы только в записях, где при обращении указана причина отсутствия
        frame = frame.loc[frame["Reason for absence"] != 0].reset_index(drop=True)
        features = frame[ABSENCE_FEATURES]
        target = frame[ABSENCE_TARGET]
        employees = frame["ID"]

        # ID нужен только для разбиения. У сотрудника есть записи только в одной части.
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
        train, test = next(splitter.split(features, target, groups=employees))
        x_train, x_test = features.iloc[train], features.iloc[test]
        y_train, y_test = target.iloc[train], target.iloc[test]
        folds = list(GroupKFold(n_splits=4).split(x_train, y_train, groups=employees.iloc[train]))
    else:
        raise ValueError(f"Неизвестная задача: {task}")
    return x_train, x_test, y_train, y_test, folds


def center_trajectory(values):
    """Отсчитывает координаты каждого кадра от начальной точки жеста."""
    points = np.asarray(values, dtype=float).reshape(len(values), len(MOTION_FRAMES), 2)
    return (points - points[:, :1, :]).reshape(len(values), -1)


def preprocessing(task, variant):
    """Собирает преобразования для Pipeline на обучающих строках."""
    if task == "classification":
        numbers = SimpleImputer(strategy="median")
        if variant == "scale":
            numbers = make_pipeline(numbers, StandardScaler())
        if variant == "center":
            numbers = make_pipeline(numbers, FunctionTransformer(center_trajectory))
        return ColumnTransformer([("coordinates", numbers, MOTION_COLUMNS)])

    numeric = SimpleImputer(strategy="median")
    if variant == "onehot":
        numeric = make_pipeline(numeric, StandardScaler())
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    else:
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

    categories = make_pipeline(SimpleImputer(strategy="most_frequent"), encoder)
    encoded = ColumnTransformer([
        ("numbers", numeric, ABSENCE_NUMBERS),
        ("categories", categories, ABSENCE_CATEGORIES),
    ])
    return make_pipeline(encoded, StandardScaler()) if variant == "scale" else encoded


def cv_score(task, data, model, variant="base"):
    """Считает среднюю метрику модели на фолдах CV (тест не используется)."""
    x_train, _, y_train, _, folds = data
    scoring = "f1_macro" if task == "classification" else "neg_mean_absolute_error"
    score_sign = 1 if task == "classification" else -1
    pipeline = Pipeline([("prep", preprocessing(task, variant)), ("model", model)])
    return score_sign * float(cross_val_score(
        pipeline, x_train, y_train, scoring=scoring, cv=folds, error_score="raise",
    ).mean())


def search_settings(task, data, model, grid, variants):
    """Прогоняет варианты предобработки и GridSearchCV на одних и тех же фолдах."""
    x_train, _, y_train, _, folds = data
    scoring = "f1_macro" if task == "classification" else "neg_mean_absolute_error"
    rows = []
    model_grid = {f"model__{key}": values for key, values in grid.items()}
    for variant in variants:
        pipeline = Pipeline([("prep", preprocessing(task, variant)), ("model", model)])
        baseline = cv_score(task, data, model, variant)
        search = GridSearchCV(
            pipeline, model_grid, scoring=scoring, cv=folds, refit=False, error_score="raise",
        )
        search.fit(x_train, y_train)
        params = {key.removeprefix("model__"): value for key, value in search.best_params_.items()}
        score_sign = 1 if task == "classification" else -1
        rows.extend([
            {"Подготовка": variant, "Настройки": "По умолчанию",
             "Параметры": {}, "CV": baseline},
            {"Подготовка": variant, "Настройки": "Подбор параметров",
             "Параметры": params, "CV": score_sign * search.best_score_},
        ])

    table = pd.DataFrame(rows)
    selected = table.loc[table["CV"].idxmax() if task == "classification" else table["CV"].idxmin()]
    return table, selected["Подготовка"], selected["Параметры"]


def evaluate(task, data, reference, custom, variant, params):
    """Обучает 4 варианта (sklearn/свой x базовый/после CV) и считает метрики на тесте."""
    x_train, x_test, y_train, y_test, _ = data
    models = [
        ("sklearn", "Базовый", reference, "base"),
        ("sklearn", "После CV", clone(reference).set_params(**params), variant),
        ("Свой", "Базовый", custom, "base"),
        ("Свой", "После CV", clone(custom).set_params(**params), variant),
    ]
    scores = []
    fitted = {}
    for implementation, variant_name, model, prep_name in models:
        pipeline = make_pipeline(preprocessing(task, prep_name), clone(model))
        pipeline.fit(x_train, y_train)
        prediction = pipeline.predict(x_test)
        if task == "classification":
            metrics = {"F1 macro": f1_score(y_test, prediction, average="macro"),
                       "Accuracy": accuracy_score(y_test, prediction)}
        else:
            metrics = {"MAE": mean_absolute_error(y_test, prediction),
                       "RMSE": root_mean_squared_error(y_test, prediction)}
        scores.append({"implementation": implementation, "version": variant_name, **metrics})
        fitted[implementation, variant_name] = pipeline
    return pd.DataFrame(scores), fitted


def save_results(lab, classification_scores, regression_scores, regression_cv):
    """Сохраняет тестовые метрики (и CV MAE для sklearn) в results/."""
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    regression_scores = regression_scores.copy()
    # в свои модели переносятся настройки sklearn, поэтому CV MAE есть только у sklearn
    regression_scores["CV MAE"] = np.nan
    regression_scores.loc[
        (regression_scores["implementation"] == "sklearn") & (regression_scores["version"] == "Базовый"),
        "CV MAE",
    ] = regression_cv.iloc[0]["CV"]
    regression_scores.loc[
        (regression_scores["implementation"] == "sklearn") & (regression_scores["version"] == "После CV"),
        "CV MAE",
    ] = regression_cv["CV"].min()
    for task, scores in [("classification", classification_scores), ("regression", regression_scores)]:
        scores.assign(lab=lab, task=task).to_csv(results / f"{lab}_{task}.csv", index=False)


def compare_scores(scores, metric):
    """Форматирует основные попарные сравнения для вывода в ноутбуке."""
    values = scores.set_index(["implementation", "version"])[metric]
    library_start = values["sklearn", "Базовый"]
    library_cv = values["sklearn", "После CV"]
    custom_start = values["Свой", "Базовый"]
    custom_cv = values["Свой", "После CV"]
    fmt = ",.2f" if metric in ("MAE", "RMSE") else ".4f"
    return (
        f"  sklearn после CV vs базовый sklearn: {library_cv:{fmt}} vs {library_start:{fmt}}\n"
        f"  свой базовый vs базовый sklearn:     {custom_start:{fmt}} vs {library_start:{fmt}}\n"
        f"  свой после CV vs sklearn после CV:   {custom_cv:{fmt}} vs {library_cv:{fmt}}\n"
        f"  свой после CV vs свой базовый:       {custom_cv:{fmt}} vs {custom_start:{fmt}}"
    )
