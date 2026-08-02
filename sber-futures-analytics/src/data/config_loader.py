"""Загрузка конфигурации приложения из YAML и переменных окружения."""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import yaml
from dotenv import load_dotenv
# Подтягиваем секреты из .env один раз при импорте модуля.
load_dotenv()
#_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "settings.yaml"
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_CONFIG_PATH = PROJECT_ROOT / "config" / "settings.yaml"
@dataclass
class InstrumentConfig:
    ticker: str
    engine: str
    market: str
    board: str
@dataclass
class DataConfig:
    history_start: str
    candles_interval: int
    daily_interval: int
    weekly_interval: int
    storage_path: str
@dataclass
class SessionConfig:
    start_time: str
    cluster_minutes: int
@dataclass
class StrategyConfig:
    atr_period: int
    atr_sl_multiplier: float
    risk_reward: float
    volume_spike_factor: float
    channel_atr_mult: float
    donchian_period: int
@dataclass
class Secrets:
    """Ключи берутся исключительно из окружения, в репозиторий не попадают."""
    yandex_api_key: str = field(default_factory=lambda: os.getenv("YANDEX_GPT_API_KEY", ""))
    yandex_folder_id: str = field(default_factory=lambda: os.getenv("YANDEX_GPT_FOLDER_ID", ""))
@dataclass
class AppConfig:
    instrument: InstrumentConfig
    data: DataConfig
    session: SessionConfig
    strategy: StrategyConfig
    secrets: Secrets
    raw: dict[str, Any]
def load_config(path: Path = _CONFIG_PATH) -> AppConfig:
    """Читает YAML-конфиг и собирает типизированный объект настроек.
    Секретные ключи подмешиваются из переменных окружения, чтобы
    случайно не оказаться в системе контроля версий.
    """
    if not path.exists():
        raise FileNotFoundError(f"Не найден файл конфигурации: {path}")
    with path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    return AppConfig(
        instrument=InstrumentConfig(**raw["instrument"]),
        data=DataConfig(**raw["data"]),
        session=SessionConfig(**raw["session"]),
        strategy=StrategyConfig(**raw["strategy"]),
        secrets=Secrets(),
        raw=raw,
    )