# filepath: src/data/preprocess.py
"""
Модуль для предобработки данных и создания признаков.
Содержит функции для очистки, feature engineering и подготовки данных для ML.
"""
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Базовые константы
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Целевая переменная
TARGET_COLUMN = "price"

# Числовые признаки
NUMERICAL_FEATURES = [
    "total_area",
    "living_area",
    "kitchen_area",
    "rooms",
    "floor",
    "total_floors",
    "distance_to_metro_minutes",
]

# Категориальные признаки
CATEGORICAL_FEATURES = [
    "has_balcony",
    "repair_type",
    "building_type",
    "floor_category",
]

# Все признаки для модели (после feature engineering)
MODEL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


def load_data(input_path: Path = None) -> pd.DataFrame:
    """
    Загружает данные из CSV файла.

    Args:
        input_path: Путь к файлу с данными

    Returns:
        DataFrame с загруженными данными

    Raises:
        FileNotFoundError: Если файл не найден
    """
    if input_path is None:
        input_path = DATA_RAW_DIR / "mock_data.csv"

    if not input_path.exists():
        raise FileNotFoundError(f"Файл не найден: {input_path}")

    df = pd.read_csv(input_path, encoding="utf-8")
    print(f"Загружено данных: {len(df)} записей, {len(df.columns)} колонок")

    return df


def create_floor_category(floor: int, total_floors: int) -> str:
    """
    Создает категорию этажа на основе номера этажа и общего числа этажей.

    Args:
        floor: Номер этажа квартиры
        total_floors: Общее количество этажей в доме

    Returns:
        Категория этажа: 'первый', 'последний', 'средний'
    """
    if pd.isna(floor) or pd.isna(total_floors):
        return "средний"

    floor = int(floor)
    total_floors = int(total_floors)

    if floor == 1:
        return "первый"
    elif floor == total_floors:
        return "последний"
    else:
        return "средний"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Создает новые признаки из существующих данных (Feature Engineering).

    Args:
        df: Исходный DataFrame

    Returns:
        DataFrame с новыми признаками
    """
    df = df.copy()

    # Категория этажа
    df["floor_category"] = df.apply(
        lambda row: create_floor_category(row.get("floor", np.nan), row.get("total_floors", np.nan)),
        axis=1
    )

    # Отношение жилой площади к общей
    df["living_area_ratio"] = np.where(
        df["total_area"] > 0,
        df["living_area"] / df["total_area"],
        0.0
    )

    # Отношение кухни к общей площади
    df["kitchen_area_ratio"] = np.where(
        df["total_area"] > 0,
        df["kitchen_area"] / df["total_area"],
        0.0
    )

    # Логарифм расстояния до метро (для уменьшения влияния выбросов)
    df["log_distance_to_metro"] = np.log1p(df["distance_to_metro_minutes"])

    return df


def fill_missing_values(df: pd.DataFrame, is_train: bool = True) -> pd.DataFrame:
    """
    Заполняет пропущенные значения.

    Args:
        df: DataFrame с пропусками
        is_train: Флаг, указывающий что это тренировочные данные
                  (для вычисления статистик)

    Returns:
        DataFrame без пропусков
    """
    df = df.copy()

    # Числовые признаки - медиана
    for col in NUMERICAL_FEATURES:
        if col in df.columns:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)

    # Категориальные признаки - мода
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            mode_val = df[col].mode()
            fill_value = mode_val[0] if not mode_val.empty else "unknown"
            df[col] = df[col].fillna(fill_value)

    # has_balcony - приводим к bool
    if "has_balcony" in df.columns:
        df["has_balcony"] = df["has_balcony"].astype(bool)

    return df


def remove_outliers(df: pd.DataFrame, threshold: float = 3.0) -> pd.DataFrame:
    """
    Удаляет выбросы из числовых признаков по Z-score.

    Args:
        df: DataFrame с данными
        threshold: Порог для Z-score (по умолчанию 3 стандартных отклонения)

    Returns:
        DataFrame без выбросов
    """
    df = df.copy()
    initial_len = len(df)

    # Удаляем выбросы по цене
    price_mean = df["price"].mean()
    price_std = df["price"].std()
    if price_std > 0:
        z_scores_price = np.abs((df["price"] - price_mean) / price_std)
        df = df[z_scores_price < threshold]

    # Удаляем выбросы по площади
    area_mean = df["total_area"].mean()
    area_std = df["total_area"].std()
    if area_std > 0:
        z_scores_area = np.abs((df["total_area"] - area_mean) / area_std)
        df = df[z_scores_area < threshold]

    # Удаляем нелепые значения
    df = df[df["total_area"] > 10]
    df = df[df["price"] > 1_000_000]
    df = df[df["rooms"] > 0]
    df = df[df["floor"] > 0]
    df = df[df["total_floors"] > 0]

    print(f"Удалено выбросов: {initial_len - len(df)} записей")
    print(f"После удаления выбросов: {len(df)} записей")

    return df


def preprocess_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Полный пайплайн предобработки данных для обучения модели.

    Args:
        df: Исходный DataFrame
        test_size: Доля данных для тестовой выборки
        random_state: Сид для воспроизводимости

    Returns:
        X_train, X_test, y_train, y_test
    """
    print("=" * 60)
    print("Начало предобработки данных...")
    print("=" * 60)

    # Заполнение пропусков
    print("\n[1/4] Заполнение пропусков...")
    df = fill_missing_values(df, is_train=True)

    # Удаление выбросов
    print("\n[2/4] Удаление выбросов...")
    df = remove_outliers(df)

    # Создание признаков
    print("\n[3/4] Feature Engineering...")
    df = engineer_features(df)

    # Разделение на признаки и целевую переменную
    print("\n[4/4] Разделение на train/test...")
    X = df[MODEL_FEATURES].copy()
    y = df[TARGET_COLUMN].copy()

    # Разделение на train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    print(f"\nTrain set: {len(X_train)} записей")
    print(f"Test set: {len(X_test)} записей")
    print(f"Признаков: {len(MODEL_FEATURES)}")

    return X_train, X_test, y_train, y_test


def save_processed_data(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    output_dir: Path = None
) -> None:
    """
    Сохраняет предобработанные данные в CSV файлы.

    Args:
        X_train: Тренировочные признаки
        X_test: Тестовые признаки
        y_train: Тренировочные целевые значения
        y_test: Тестовые целевые значения
        output_dir: Директория для сохранения
    """
    if output_dir is None:
        output_dir = DATA_PROCESSED_DIR

    output_dir.mkdir(parents=True, exist_ok=True)

    X_train.to_csv(output_dir / "X_train.csv", index=False, encoding="utf-8")
    X_test.to_csv(output_dir / "X_test.csv", index=False, encoding="utf-8")
    y_train.to_csv(output_dir / "y_train.csv", index=False, encoding="utf-8")
    y_test.to_csv(output_dir / "y_test.csv", index=False, encoding="utf-8")

    print(f"\nПредобработанные данные сохранены в {output_dir}")


def preprocess_single_apartment(apartment_dict: dict) -> pd.DataFrame:
    """
    Предобрабатывает данные одной квартиры для инференса.
    Используется в API для предсказания цены.

    Args:
        apartment_dict: Словарь с параметрами квартиры

    Returns:
        DataFrame с одной строкой предобработанных данных
    """
    df = pd.DataFrame([apartment_dict])

    # Заполнение пропусков
    df = fill_missing_values(df, is_train=False)

    # Feature Engineering
    df = engineer_features(df)

    # Оставляем только нужные признаки
    df = df[MODEL_FEATURES]

    return df


def run_preprocessing_pipeline(input_path: Path = None) -> None:
    """
    Запускает полный пайплайн предобработки.

    Args:
        input_path: Путь к исходным данным
    """
    # Загрузка данных
    df = load_data(input_path)

    # Предобработка
    X_train, X_test, y_train, y_test = preprocess_data(df)

    # Сохранение
    save_processed_data(X_train, X_test, y_train, y_test)

    print("\n" + "=" * 60)
    print("Пайплайн предобработки завершен успешно!")
    print("=" * 60)


if __name__ == "__main__":
    run_preprocessing_pipeline()