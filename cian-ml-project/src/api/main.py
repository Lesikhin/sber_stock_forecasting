# filepath: src/api/main.py
"""
FastAPI сервер для инференса модели предсказания стоимости квартир.
Предоставляет REST API для предсказания цены и получения информации о модели.
"""
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Базовые константы
PROJECT_ROOT = Path(__file__).parent.parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "models"

# Глобальный предиктор (загружается при старте)
predictor = None


# ==================== Pydantic схемы ====================

class ApartmentFeatures(BaseModel):
    """Схема входных данных для предсказания цены квартиры."""
    
    total_area: float = Field(
        ..., gt=10, lt=500,
        description="Общая площадь квартиры, м²",
        example=65.5
    )
    living_area: float = Field(
        ..., gt=5, lt=400,
        description="Жилая площадь, м²",
        example=40.2
    )
    kitchen_area: float = Field(
        ..., gt=3, lt=100,
        description="Площадь кухни, м²",
        example=12.3
    )
    rooms: int = Field(
        ..., ge=1, le=5,
        description="Количество комнат",
        example=2
    )
    floor: int = Field(
        ..., ge=1, le=100,
        description="Этаж квартиры",
        example=5
    )
    total_floors: int = Field(
        ..., ge=1, le=100,
        description="Общее количество этажей в доме",
        example=12
    )
    distance_to_metro_minutes: float = Field(
        ..., ge=1, le=120,
        description="Расстояние до метро, минуты",
        example=10.0
    )
    has_balcony: bool = Field(
        ...,
        description="Наличие балкона",
        example=True
    )
    repair_type: str = Field(
        ...,
        description="Тип ремонта",
        example="евроремонт"
    )
    building_type: str = Field(
        ...,
        description="Тип здания",
        example="монолитный"
    )
    geo_lat: Optional[float] = Field(
        None, ge=55.0, le=56.0,
        description="Широта (опционально)",
        example=55.75
    )
    geo_lon: Optional[float] = Field(
        None, ge=37.0, le=38.0,
        description="Долгота (опционально)",
        example=37.62
    )
    
    @validator("repair_type")
    def validate_repair_type(cls, v: str) -> str:
        """Валидация типа ремонта."""
        allowed = ["без отделки", "косметический", "евроремонт", "дизайнерский"]
        if v not in allowed:
            raise ValueError(
                f"repair_type должен быть одним из: {allowed}. Получено: {v}"
            )
        return v
    
    @validator("building_type")
    def validate_building_type(cls, v: str) -> str:
        """Валидация типа здания."""
        allowed = ["кирпичный", "монолитный", "панельный", "блочный"]
        if v not in allowed:
            raise ValueError(
                f"building_type должен быть одним из: {allowed}. Получено: {v}"
            )
        return v
    
    @validator("floor")
    def validate_floor(cls, v: int, values: Dict[str, Any]) -> int:
        """Валидация этажа (не больше total_floors)."""
        total_floors = values.get("total_floors")
        if total_floors is not None and v > total_floors:
            raise ValueError(
                f"floor ({v}) не может быть больше total_floors ({total_floors})"
            )
        return v
    
    class Config:
        schema_extra = {
            "example": {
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
        }


class PredictionResponse(BaseModel):
    """Схема ответа API с предсказанием."""
    
    predicted_price: float = Field(..., description="Предсказанная цена, ₽")
    confidence_interval: list = Field(
        ..., description="Доверительный интервал [min, max]"
    )
    mae: float = Field(..., description="Средняя абсолютная ошибка модели")
    shap_explanation: Optional[Dict[str, Any]] = Field(
        None, description="SHAP объяснение предсказания"
    )


class HealthResponse(BaseModel):
    """Схема ответа health check."""
    
    status: str = Field(..., description="Статус сервиса")
    model_loaded: bool = Field(..., description="Загружена ли модель")
    model_name: Optional[str] = Field(None, description="Имя модели")


class ModelInfoResponse(BaseModel):
    """Схема ответа с информацией о модели."""
    
    model_name: str
    model_type: str
    best_iteration: Optional[int]
    metrics: Dict[str, Any]
    features: list


# ==================== Lifespan ====================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Контекстный менеджер для загрузки ресурсов при старте приложения.
    Загружает модель в память один раз при запуске.
    """
    global predictor
    
    logger.info("=" * 60)
    logger.info("Запуск Cian Price Predictor API")
    logger.info("=" * 60)
    
    # Проверяем наличие модели
    model_path = MODELS_DIR / "cian_catboost.cbm"
    if not model_path.exists():
        logger.warning(
            f"Модель не найдена: {model_path}. "
            "API запустится, но /predict вернет ошибку. "
            "Запустите обучение: python src/models/train.py"
        )
        predictor = None
    else:
        try:
            # Импортируем здесь, чтобы избежать ошибок при отсутствии модели
            from src.models.predict import get_predictor
            predictor = get_predictor()
            logger.info("✅ Модель успешно загружена в память")
        except Exception as e:
            logger.error(f"❌ Ошибка загрузки модели: {e}")
            predictor = None
    
    yield
    
    # Очистка при shutdown
    logger.info("Остановка API...")
    predictor = None


# ==================== FastAPI app ====================

app = FastAPI(
    title="Cian Price Predictor API",
    description=(
        "REST API для предсказания стоимости квартир на основе данных с Циан. "
        "Использует модель CatBoost с SHAP объяснениями."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# CORS middleware (для UI на Streamlit)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== Эндпоинты ====================

@app.get("/")
async def root() -> Dict[str, str]:
    """Корневой эндпоинт с приветствием."""
    return {
        "message": "Cian Price Predictor API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """
    Проверка статуса сервиса.
    Используется для healthcheck в Docker и мониторинга.
    """
    return HealthResponse(
        status="healthy" if predictor is not None else "degraded",
        model_loaded=predictor is not None,
        model_name="cian_catboost" if predictor is not None else None,
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict_price(apartment: ApartmentFeatures) -> PredictionResponse:
    """
    Предсказание цены квартиры.
    
    Принимает параметры квартиры и возвращает предсказанную цену
    с доверительным интервалом и SHAP объяснением.
    
    Args:
        apartment: Параметры квартиры (Pydantic модель)
        
    Returns:
        PredictionResponse с ценой и объяснением
        
    Raises:
        HTTPException: Если модель не загружена или произошла ошибка
    """
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Модель не загружена. "
                "Запустите обучение: python src/models/train.py"
            ),
        )
    
    try:
        # Конвертируем в словарь
        apartment_dict = apartment.dict()
        
        # Заполняем None для координат (если не переданы)
        if apartment_dict.get("geo_lat") is None:
            apartment_dict["geo_lat"] = 55.75
        if apartment_dict.get("geo_lon") is None:
            apartment_dict["geo_lon"] = 37.62
        
        # Предсказание
        result = predictor.predict_price(
            apartment_features=apartment_dict,
            return_shap=True,
            top_n_features=5,
        )
        
        return PredictionResponse(**result)
    
    except Exception as e:
        logger.error(f"Ошибка предсказания: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Ошибка предсказания: {str(e)}",
        )


@app.get("/model-info", response_model=ModelInfoResponse)
async def get_model_info() -> ModelInfoResponse:
    """
    Получение информации о модели: метаданные и метрики.
    """
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Модель не загружена",
        )
    
    metadata = predictor.metadata
    metrics = predictor.metrics
    
    return ModelInfoResponse(
        model_name=metadata.get("model_name", "cian_catboost"),
        model_type=metadata.get("model_type", "CatBoostRegressor"),
        best_iteration=metadata.get("best_iteration"),
        metrics=metrics,
        features=metadata.get("features", []),
    )


@app.get("/metrics")
async def get_metrics() -> Dict[str, Any]:
    """Получение метрик модели (упрощенный эндпоинт)."""
    metrics_path = REPORTS_DIR / "metrics.json"
    
    if not metrics_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Метрики не найдены. Запустите обучение модели.",
        )
    
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    
    return metrics


# ==================== Запуск сервера ====================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )