import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from sklearn.model_selection import TimeSeriesSplit
import logging
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def get_feature_columns(df):
    """Определяет список колонок, которые будут использоваться как признаки."""
    exclude_cols = ['date', 'target_return_1', 'target_direction_1', 'target_return_5', 'target_direction_5']
    return [col for col in df.columns if col not in exclude_cols]

def train_models(df, horizons=[1, 5], feature_cols=None):
    """
    Обучает модели CatBoost с использованием Walk-Forward валидации для нескольких горизонтов.
    
    Args:
        df (pd.DataFrame): DataFrame с признаками и таргетами.
        horizons (list): Список горизонтов предсказания.
        feature_cols (list): Список колонок-признаков (если None, используется get_feature_columns).
        
    Returns:
        dict: Словарь обученных моделей {horizon: model}.
    """
    if feature_cols is None:
        feature_cols = get_feature_columns(df)
    
    X = df[feature_cols]
    cat_features = ['is_friday', 'is_monday', 'is_tax_period_end']
    cat_features = [col for col in cat_features if col in feature_cols]
    
    models = {}
    tscv = TimeSeriesSplit(n_splits=5)

    for h in horizons:
        target_col = f'target_direction_{h}'
        y = df[target_col]
        logging.info(f"Начало обучения модели для горизонта {h} день...")
        
        best_model = None
        for fold, (train_index, test_index) in enumerate(tscv.split(X)):
            X_train, X_test = X.iloc[train_index], X.iloc[test_index]
            y_train, y_test = y.iloc[train_index], y.iloc[test_index]
            
            model = CatBoostClassifier(
                iterations=300,
                learning_rate=0.05,
                depth=6,
                loss_function='Logloss',
                eval_metric='AUC',
                random_seed=42,
                verbose=0
            )
            
            model.fit(
                X_train, y_train,
                cat_features=cat_features,
                eval_set=(X_test, y_test),
                early_stopping_rounds=50
            )
            best_model = model
            
        logging.info(f"Обучение модели для горизонта {h} день завершено.")
        models[h] = best_model
        
    return models

def save_models(models, base_path='models'):
    """Сохраняет словарь моделей на диск."""
    os.makedirs(base_path, exist_ok=True)
    for h, model in models.items():
        path = os.path.join(base_path, f'sber_catboost_{h}d.cbm')
        model.save_model(path)
        logging.info(f"Модель {h}d сохранена в {path}")

def load_models(horizons=[1, 5], base_path='models'):
    """Загружает словарь моделей с диска."""
    models = {}
    for h in horizons:
        path = os.path.join(base_path, f'sber_catboost_{h}d.cbm')
        model = CatBoostClassifier()
        model.load_model(path)
        models[h] = model
    return models