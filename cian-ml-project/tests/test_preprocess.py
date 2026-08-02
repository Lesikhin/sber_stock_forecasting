# filepath: tests/test_preprocess.py
"""
Тесты для модуля предобработки данных.
"""
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

# Добавляем корень проекта в путь
import sys
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.preprocess import (
    create_floor_category,
    engineer_features,
    fill_missing_values,
    remove_outliers,
    preprocess_single_apartment,
)


class TestCreateFloorCategory:
    """Тесты для функции create_floor_category."""
    
    def test_first_floor(self):
        """Тест первого этажа."""
        result = create_floor_category(1, 10)
        assert result == "первый"
    
    def test_last_floor(self):
        """Тест последнего этажа."""
        result = create_floor_category(10, 10)
        assert result == "последний"
    
    def test_middle_floor(self):
        """Тест среднего этажа."""
        result = create_floor_category(5, 10)
        assert result == "средний"
    
    def test_nan_values(self):
        """Тест обработки NaN значений."""
        result = create_floor_category(np.nan, 10)
        assert result == "средний"
        
        result = create_floor_category(5, np.nan)
        assert result == "средний"


class TestEngineerFeatures:
    """Тесты для функции engineer_features."""
    
    @pytest.fixture
    def sample_df(self):
        """Создает тестовый DataFrame."""
        return pd.DataFrame({
            "total_area": [50.0, 100.0],
            "living_area": [30.0, 60.0],
            "kitchen_area": [10.0, 20.0],
            "floor": [1, 5],
            "total_floors": [10, 10],
            "distance_to_metro_minutes": [10.0, 20.0],
        })
    
    def test_creates_floor_category(self, sample_df):
        """Тест создания категории этажа."""
        result = engineer_features(sample_df)
        assert "floor_category" in result.columns
        assert result["floor_category"].iloc[0] == "первый"
        assert result["floor_category"].iloc[1] == "средний"
    
    def test_creates_area_ratios(self, sample_df):
        """Тест создания отношений площадей."""
        result = engineer_features(sample_df)
        
        assert "living_area_ratio" in result.columns
        assert "kitchen_area_ratio" in result.columns
        
        # Проверяем корректность расчета
        expected_living_ratio = 30.0 / 50.0
        assert abs(result["living_area_ratio"].iloc[0] - expected_living_ratio) < 0.01
    
    def test_creates_log_distance(self, sample_df):
        """Тест создания логарифма расстояния."""
        result = engineer_features(sample_df)
        assert "log_distance_to_metro" in result.columns
        
        expected_log = np.log1p(10.0)
        assert abs(result["log_distance_to_metro"].iloc[0] - expected_log) < 0.01


class TestFillMissingValues:
    """Тесты для функции fill_missing_values."""
    
    @pytest.fixture
    def df_with_nans(self):
        """Создает DataFrame с пропусками."""
        return pd.DataFrame({
            "total_area": [50.0, np.nan, 70.0],
            "living_area": [30.0, 40.0, np.nan],
            "kitchen_area": [10.0, 15.0, 20.0],
            "rooms": [1, 2, np.nan],
            "floor": [1, 5, 3],
            "total_floors": [10, 12, np.nan],
            "distance_to_metro_minutes": [10.0, np.nan, 15.0],
            "has_balcony": [True, False, True],
            "repair_type": ["косметический", "евроремонт", "косметический"],
            "building_type": ["панельный", "монолитный", "панельный"],
            "floor_category": ["первый", "средний", "средний"],
        })
    
    def test_fills_numerical_nans(self, df_with_nans):
        """Тест заполнения числовых пропусков медианой."""
        result = fill_missing_values(df_with_nans)
        
        # Проверяем, что пропусков нет
        assert result["total_area"].isna().sum() == 0
        assert result["living_area"].isna().sum() == 0
        assert result["rooms"].isna().sum() == 0
    
    def test_fills_categorical_nans(self, df_with_nans):
        """Тест заполнения категориальных пропусков модой."""
        result = fill_missing_values(df_with_nans)
        
        assert result["repair_type"].isna().sum() == 0
        assert result["building_type"].isna().sum() == 0
    
    def test_converts_has_balcony_to_bool(self, df_with_nans):
        """Тест конвертации has_balcony в bool."""
        result = fill_missing_values(df_with_nans)
        
        assert result["has_balcony"].dtype == bool


class TestRemoveOutliers:
    """Тесты для функции remove_outliers."""
    
    @pytest.fixture
    def df_with_outliers(self):
        """Создает DataFrame с выбросами."""
        return pd.DataFrame({
            "price": [10_000_000, 15_000_000, 12_000_000, 100_000_000, 13_000_000],
            "total_area": [50, 70, 60, 500, 55],
            "rooms": [2, 3, 2, 10, 2],
            "floor": [5, 7, 6, 3, 5],
            "total_floors": [10, 12, 10, 15, 10],
        })
    
    def test_removes_price_outliers(self, df_with_outliers):
        """Тест удаления выбросов по цене."""
        result = remove_outliers(df_with_outliers, threshold=2.0)
        
        # Экстремальная цена должна быть удалена
        assert len(result) < len(df_with_outliers)
        assert result["price"].max() < 50_000_000
    
    def test_removes_area_outliers(self, df_with_outliers):
        """Тест удаления выбросов по площади."""
        result = remove_outliers(df_with_outliers, threshold=2.0)
        
        # Экстремальная площадь должна быть удалена
        assert result["total_area"].max() < 200
    
    def test_removes_invalid_values(self):
        """Тест удаления невалидных значений."""
        df = pd.DataFrame({
            "price": [10_000_000, 500_000, 15_000_000],
            "total_area": [50, 5, 70],
            "rooms": [2, 0, 3],
            "floor": [5, 3, 0],
            "total_floors": [10, 12, 0],
        })
        
        result = remove_outliers(df)
        
        # Все невалидные строки должны быть удалены
        assert len(result) == 1
        assert result["price"].iloc[0] == 10_000_000


class TestPreprocessSingleApartment:
    """Тесты для функции preprocess_single_apartment."""
    
    @pytest.fixture
    def apartment_dict(self):
        """Создает тестовый словарь квартиры."""
        return {
            "total_area": 65.5,
            "living_area": 40.2,
            "kitchen_area": 12.3,
            "rooms": 2,
            "floor": 5,
            "total_floors": 12,
            "distance_to_metro_minutes": 10.0,
            "has_balcony": True,
            "repair_type": "евроремонт",
            "building_type": "монолитный",
            "geo_lat": 55.75,
            "geo_lon": 37.62,
        }
    
    def test_returns_dataframe(self, apartment_dict):
        """Тест возврата DataFrame."""
        result = preprocess_single_apartment(apartment_dict)
        
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 1
    
    def test_creates_engineered_features(self, apartment_dict):
        """Тест создания новых признаков."""
        result = preprocess_single_apartment(apartment_dict)
        
        assert "floor_category" in result.columns
        assert "living_area_ratio" in result.columns
        assert "kitchen_area_ratio" in result.columns
        assert "log_distance_to_metro" in result.columns
    
    def test_handles_missing_values(self):
        """Тест обработки пропусков."""
        apartment = {
            "total_area": 65.5,
            "living_area": np.nan,
            "kitchen_area": 12.3,
            "rooms": 2,
            "floor": 5,
            "total_floors": 12,
            "distance_to_metro_minutes": 10.0,
            "has_balcony": True,
            "repair_type": "евроремонт",
            "building_type": "монолитный",
        }
        
        result = preprocess_single_apartment(apartment)
        
        # Пропуски должны быть заполнены
        assert result["living_area"].isna().sum() == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])