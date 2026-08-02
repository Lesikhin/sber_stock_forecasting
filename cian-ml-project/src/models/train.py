# filepath: src/models/train.py
"""
Модуль для обучения модели CatBoost и генерации отчетов.
"""
import json
from pathlib import Path
from typing import Dict, Any

import joblib
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Базовые константы
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Целевая переменная
TARGET_COLUMN = "price"

# Категориальные признаки (для CatBoost)
CATEGORICAL_FEATURES = [
    "has_balcony",
    "repair_type",
    "building_type",
    "floor_category",
]


def load_processed_data() -> tuple:
    """
    Загружает предобработанные данные из CSV файлов.

    Returns:
        X_train, X_test, y_train, y_test
    """
    print("Загрузка предобработанных данных...")

    X_train = pd.read_csv(DATA_PROCESSED_DIR / "X_train.csv")
    X_test = pd.read_csv(DATA_PROCESSED_DIR / "X_test.csv")
    y_train = pd.read_csv(DATA_PROCESSED_DIR / "y_train.csv").squeeze()
    y_test = pd.read_csv(DATA_PROCESSED_DIR / "y_test.csv").squeeze()

    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    return X_train, X_test, y_train, y_test


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Вычисляет метрики качества модели.

    Args:
        y_true: Истинные значения
        y_pred: Предсказанные значения

    Returns:
        Словарь с метриками
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    # MAPE с защитой от деления на ноль
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

    return {
        "mae": round(float(mae), 2),
        "rmse": round(float(rmse), 2),
        "mape": round(float(mape), 2),
        "r2": round(float(r2), 4),
    }


def train_catboost_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> CatBoostRegressor:
    """
    Обучает модель CatBoostRegressor.

    Args:
        X_train: Тренировочные признаки
        y_train: Тренировочные целевые значения
        X_test: Тестовые признаки
        y_test: Тестовые целевые значения

    Returns:
        Обученная модель CatBoost
    """
    print("\n" + "=" * 60)
    print("Обучение модели CatBoost...")
    print("=" * 60)

    # Приводим has_balcony к строке для корректной работы cat_features
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train["has_balcony"] = X_train["has_balcony"].astype(str)
    X_test["has_balcony"] = X_test["has_balcony"].astype(str)

    # Гиперпараметры модели
    model_params = {
        "iterations": 1000,
        "learning_rate": 0.05,
        "depth": 6,
        "l2_leaf_reg": 3,
        "random_seed": 42,
        "verbose": 100,
        "loss_function": "MAE",
        "eval_metric": "MAE",
        "task_type": "CPU",
    }

    model = CatBoostRegressor(**model_params)

    # Обучение модели
    model.fit(
        X_train,
        y_train,
        cat_features=CATEGORICAL_FEATURES,
        eval_set=(X_test, y_test),
        early_stopping_rounds=50,
        use_best_model=True,
        verbose=100,
    )

    print(f"\nМодель обучена. Лучшая итерация: {model.get_best_iteration()}")

    return model


def evaluate_model(
    model: CatBoostRegressor,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, Any]:
    """
    Оценивает качество модели на train и test выборках.

    Args:
        model: Обученная модель
        X_train, y_train: Тренировочные данные
        X_test, y_test: Тестовые данные

    Returns:
        Словарь с метриками и предсказаниями
    """
    print("\n" + "=" * 60)
    print("Оценка качества модели...")
    print("=" * 60)

    # Предсказания
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    # Метрики
    train_metrics = calculate_metrics(y_train.values, y_train_pred)
    test_metrics = calculate_metrics(y_test.values, y_test_pred)

    print("\nTrain метрики:")
    for metric, value in train_metrics.items():
        print(f"  {metric}: {value}")

    print("\nTest метрики:")
    for metric, value in test_metrics.items():
        print(f"  {metric}: {value}")

    return {
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "y_train_pred": y_train_pred,
        "y_test_pred": y_test_pred,
    }


def save_feature_importance(model: CatBoostRegressor) -> None:
    """
    Сохраняет важность признаков в JSON и выводит в консоль.

    Args:
        model: Обученная модель CatBoost
    """
    print("\n" + "=" * 60)
    print("Важность признаков:")
    print("=" * 60)

    feature_importance = model.get_feature_importance()
    feature_names = model.feature_names_

    # Сортировка по важности
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": feature_importance
    }).sort_values("importance", ascending=False)

    # Вывод в консоль
    for _, row in importance_df.iterrows():
        print(f"  {row['feature']}: {row['importance']:.2f}")

    # Сохранение в JSON
    importance_dict = {
        row["feature"]: round(float(row["importance"]), 4)
        for _, row in importance_df.iterrows()
    }

    with open(REPORTS_DIR / "feature_importance.json", "w", encoding="utf-8") as f:
        json.dump(importance_dict, f, ensure_ascii=False, indent=2)

    print(f"\nВажность признаков сохранена в {REPORTS_DIR / 'feature_importance.json'}")


def generate_shap_analysis(
    model: CatBoostRegressor,
    X_test: pd.DataFrame,
    max_samples: int = 100
) -> None:
    """
    Генерирует SHAP анализ для интерпретации модели.

    Args:
        model: Обученная модель
        X_test: Тестовые данные
        max_samples: Максимальное количество образцов для SHAP
    """
    print("\n" + "=" * 60)
    print("Генерация SHAP анализа...")
    print("=" * 60)

    # Ограничиваем выборку для ускорения
    X_sample = X_test.sample(n=min(max_samples, len(X_test)), random_state=42)

    # Инициализация SHAP explainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # Сохранение SHAP значений
    np.save(REPORTS_DIR / "shap_values.npy", shap_values)
    X_sample.to_csv(REPORTS_DIR / "shap_sample_data.csv", index=False)

    print(f"SHAP значения сохранены для {len(X_sample)} образцов")
    print(f"Base value (среднее предсказание): {explainer.expected_value:.2f}")

    return explainer, shap_values


def save_model(model: CatBoostRegressor, model_name: str = "cian_catboost") -> Path:
    """
    Сохраняет обученную модель на диск.

    Args:
        model: Обученная модель
        model_name: Имя файла модели

    Returns:
        Путь к сохраненной модели
    """
    model_path = MODELS_DIR / f"{model_name}.cbm"
    model.save_model(str(model_path))
    print(f"\nМодель сохранена: {model_path}")

    # Также сохраняем метаданные
    metadata = {
        "model_name": model_name,
        "model_type": "CatBoostRegressor",
        "best_iteration": model.get_best_iteration(),
        "features": model.feature_names_,
        "categorical_features": CATEGORICAL_FEATURES,
    }

    with open(MODELS_DIR / f"{model_name}_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    return model_path


def save_metrics_report(metrics: Dict[str, Any]) -> None:
    """
    Сохраняет отчет с метриками в JSON файл.

    Args:
        metrics: Словарь с метриками
    """
    with open(REPORTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(f"Метрики сохранены в {REPORTS_DIR / 'metrics.json'}")


def run_training_pipeline() -> None:
    """
    Запускает полный пайплайн обучения модели.
    """
    print("\n" + "=" * 60)
    print("ЗАПУСК ПАЙПЛАЙНА ОБУЧЕНИЯ")
    print("=" * 60)

    # 1. Загрузка данных
    X_train, X_test, y_train, y_test = load_processed_data()

    # 2. Обучение модели
    model = train_catboost_model(X_train, y_train, X_test, y_test)

    # 3. Оценка модели
    evaluation_results = evaluate_model(model, X_train, y_train, X_test, y_test)

    # 4. Сохранение метрик
    save_metrics_report(evaluation_results)

    # 5. Важность признаков
    save_feature_importance(model)

    # 6. SHAP анализ
    generate_shap_analysis(model, X_test)

    # 7. Сохранение модели
    save_model(model)

    print("\n" + "=" * 60)
    print("ПАЙПЛАЙН ОБУЧЕНИЯ ЗАВЕРШЕН УСПЕШНО!")
    print("=" * 60)


if __name__ == "__main__":
    run_training_pipeline()