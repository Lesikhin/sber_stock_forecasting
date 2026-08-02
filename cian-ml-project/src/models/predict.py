# filepath: src/models/predict.py
"""
Модуль для инференса модели и генерации SHAP объяснений.
Содержит класс ModelPredictor для загрузки модели и предсказания цен.
"""
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
from catboost import CatBoostRegressor

# Базовые константы
PROJECT_ROOT = Path(__file__).parent.parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Имя модели по умолчанию
DEFAULT_MODEL_NAME = "cian_catboost"

# Целевая переменная
TARGET_COLUMN = "price"


class ModelNotFoundError(Exception):
    """Исключение при отсутствии модели на диске."""
    pass


class ModelPredictor:
    """
    Класс-обертка для загрузки модели и выполнения инференса.
    
    Реализует паттерн Singleton через class-level переменные,
    чтобы модель загружалась в память только один раз.
    """
    
    _instance: Optional["ModelPredictor"] = None
    _model: Optional[CatBoostRegressor] = None
    _explainer: Optional[shap.TreeExplainer] = None
    _metadata: Optional[Dict[str, Any]] = None
    _metrics: Optional[Dict[str, Any]] = None
    _base_value: Optional[float] = None
    
    def __new__(cls, model_name: str = DEFAULT_MODEL_NAME) -> "ModelPredictor":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        """
        Инициализация предиктора. Загружает модель и метаданные в память.
        
        Args:
            model_name: Имя модели (без расширения)
            
        Raises:
            ModelNotFoundError: Если файл модели не найден
        """
        if self._initialized:
            return
        
        self.model_name = model_name
        self._load_model()
        self._load_metadata()
        self._load_metrics()
        self._initialized = True
    
    def _load_model(self) -> None:
        """Загружает модель CatBoost с диска."""
        model_path = MODELS_DIR / f"{self.model_name}.cbm"
        
        if not model_path.exists():
            raise ModelNotFoundError(
                f"Модель не найдена: {model_path}. "
                f"Запустите сначала обучение: python src/models/train.py"
            )
        
        self._model = CatBoostRegressor()
        self._model.load_model(str(model_path))
        self._explainer = shap.TreeExplainer(self._model)
        self._base_value = float(self._explainer.expected_value)
        
        print(f"[ModelPredictor] Модель загружена: {model_path}")
        print(f"[ModelPredictor] Base value: {self._base_value:.2f}")
    
    def _load_metadata(self) -> None:
        """Загружает метаданные модели."""
        metadata_path = MODELS_DIR / f"{self.model_name}_metadata.json"
        
        if metadata_path.exists():
            with open(metadata_path, "r", encoding="utf-8") as f:
                self._metadata = json.load(f)
            print(f"[ModelPredictor] Метаданные загружены: {metadata_path}")
        else:
            print(f"[ModelPredictor] Метаданные не найдены: {metadata_path}")
            self._metadata = {}
    
    def _load_metrics(self) -> None:
        """Загружает метрики модели."""
        metrics_path = REPORTS_DIR / "metrics.json"
        
        if metrics_path.exists():
            with open(metrics_path, "r", encoding="utf-8") as f:
                self._metrics = json.load(f)
            print(f"[ModelPredictor] Метрики загружены: {metrics_path}")
        else:
            print(f"[ModelPredictor] Метрики не найдены: {metrics_path}")
            self._metrics = {}
    
    @property
    def model(self) -> CatBoostRegressor:
        """Возвращает загруженную модель."""
        if self._model is None:
            raise ModelNotFoundError("Модель не загружена")
        return self._model
    
    @property
    def metadata(self) -> Dict[str, Any]:
        """Возвращает метаданные модели."""
        return self._metadata or {}
    
    @property
    def metrics(self) -> Dict[str, Any]:
        """Возвращает метрики модели."""
        return self._metrics or {}
    
    @property
    def mae(self) -> float:
        """Возвращает MAE модели (для confidence interval)."""
        test_metrics = self._metrics.get("test_metrics", {})
        return float(test_metrics.get("mae", 0.0))
    
    def predict_price(
        self,
        apartment_features: Dict[str, Any],
        return_shap: bool = True,
        top_n_features: int = 5,
    ) -> Dict[str, Any]:
        """
        Предсказывает цену квартиры и возвращает SHAP объяснение.
        
        Args:
            apartment_features: Словарь с параметрами квартиры
            return_shap: Флаг возврата SHAP объяснения
            top_n_features: Количество топ-факторов в объяснении
            
        Returns:
            Словарь с предсказанием и объяснением
        """
        # Импортируем здесь, чтобы избежать циклических импортов
        from src.data.preprocess import preprocess_single_apartment
        
        # Предобработка
        df = preprocess_single_apartment(apartment_features)
        
        # Приводим has_balcony к строке (как при обучении)
        df = df.copy()
        if "has_balcony" in df.columns:
            df["has_balcony"] = df["has_balcony"].astype(str)
        
        # Предсказание
        predicted_price = float(self._model.predict(df)[0])
        predicted_price = max(0, predicted_price)  # Цена не может быть отрицательной
        
        # Confidence interval на основе MAE
        mae = self.mae
        confidence_interval = [
            max(0, predicted_price - mae),
            predicted_price + mae,
        ]
        
        result: Dict[str, Any] = {
            "predicted_price": round(predicted_price, 0),
            "confidence_interval": [
                round(confidence_interval[0], 0),
                round(confidence_interval[1], 0),
            ],
            "mae": round(mae, 2),
        }
        
        # SHAP объяснение
        if return_shap and self._explainer is not None:
            shap_explanation = self._compute_shap_explanation(
                df, predicted_price, top_n_features
            )
            result["shap_explanation"] = shap_explanation
        
        return result
    
    def _compute_shap_explanation(
        self,
        df: pd.DataFrame,
        predicted_price: float,
        top_n_features: int,
    ) -> Dict[str, Any]:
        """
        Вычисляет SHAP объяснение для одного объекта.
        
        Args:
            df: DataFrame с одной строкой (предобработанные данные)
            predicted_price: Предсказанная цена
            top_n_features: Количество топ-факторов
            
        Returns:
            Словарь с SHAP объяснением
        """
        shap_values = self._explainer.shap_values(df)
        shap_values = np.array(shap_values).flatten()
        
        feature_names = list(df.columns)
        feature_values = df.iloc[0].to_dict()
        
        # Формируем список фич с их вкладами
        features_impact: List[Dict[str, Any]] = []
        
        for feature_name, shap_value, feature_value in zip(
            feature_names, shap_values, feature_values.values()
        ):
            # Пропускаем технические фичи
            if feature_name in ["geo_lat", "geo_lon", "price_per_meter"]:
                continue
            
            features_impact.append({
                "feature": feature_name,
                "value": self._format_feature_value(feature_name, feature_value),
                "impact": round(float(shap_value), 0),
                "impact_abs": round(abs(float(shap_value)), 0),
            })
        
        # Сортируем по абсолютному влиянию
        features_impact.sort(key=lambda x: x["impact_abs"], reverse=True)
        
        # Топ-N факторов
        top_features = features_impact[:top_n_features]
        
        # Определяем топ-3 фактора "за" и "против"
        positive_factors = [f for f in features_impact if f["impact"] > 0][:3]
        negative_factors = [f for f in features_impact if f["impact"] < 0][:3]
        
        # Текстовое объяснение
        explanation_text = self._build_explanation_text(
            positive_factors, negative_factors
        )
        
        return {
            "base_value": round(self._base_value or 0.0, 0),
            "predicted_value": round(predicted_price, 0),
            "top_features": top_features,
            "positive_factors": positive_factors,
            "negative_factors": negative_factors,
            "explanation_text": explanation_text,
        }
    
    def _format_feature_value(self, feature_name: str, value: Any) -> str:
        """Форматирует значение фичи для человекочитаемого вывода."""
        if isinstance(value, float):
            return f"{value:.1f}"
        elif isinstance(value, bool):
            return "Да" if value else "Нет"
        else:
            return str(value)
    
    def _build_explanation_text(
        self,
        positive_factors: List[Dict[str, Any]],
        negative_factors: List[Dict[str, Any]],
    ) -> str:
        """
        Строит текстовое объяснение предсказания.
        
        Args:
            positive_factors: Факторы, увеличивающие цену
            negative_factors: Факторы, уменьшающие цену
            
        Returns:
            Текстовое объяснение
        """
        parts = []
        
        if positive_factors:
            pos_text = ", ".join(
                [
                    f"{f['feature']} (+{int(f['impact']//1000)}к)"
                    for f in positive_factors[:2]
                ]
            )
            parts.append(f"Увеличивают цену: {pos_text}")
        
        if negative_factors:
            neg_text = ", ".join(
                [
                    f"{f['feature']} ({int(f['impact']//1000)}к)"
                    for f in negative_factors[:2]
                ]
            )
            parts.append(f"Уменьшают цену: {neg_text}")
        
        if not parts:
            return "Цена соответствует среднему значению по рынку."
        
        return ". ".join(parts) + "."
    
    @classmethod
    def reset(cls) -> None:
        """Сбрасывает синглтон (для тестирования)."""
        cls._instance = None
        cls._model = None
        cls._explainer = None
        cls._metadata = None
        cls._metrics = None
        cls._base_value = None


def get_predictor(model_name: str = DEFAULT_MODEL_NAME) -> ModelPredictor:
    """
    Фабричная функция для получения экземпляра предиктора.
    
    Args:
        model_name: Имя модели
        
    Returns:
        Экземпляр ModelPredictor
    """
    return ModelPredictor(model_name=model_name)


if __name__ == "__main__":
    # Тестовый запуск инференса
    print("=" * 60)
    print("ТЕСТ ИНФЕРЕНСА")
    print("=" * 60)
    
    try:
        predictor = get_predictor()
        
        test_apartment = {
            "total_area": 65.5,
            "living_area": 40.2,
            "kitchen_area": 12.3,
            "rooms": 2,
            "floor": 5,
            "total_floors": 12,
            "distance_to_metro_minutes": 10.0,
            "has_balcony": True,
            "repair_type":