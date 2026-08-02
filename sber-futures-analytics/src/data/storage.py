"""Локальное хранение котировок в формате Parquet."""
from __future__ import annotations
import logging
from pathlib import Path
import pandas as pd
logger = logging.getLogger(__name__)
class ParquetStorage:
    """Простое файловое хранилище для загруженных свечей."""
    def __init__(self, base_path: str) -> None:
        self._base = Path(base_path)
        self._base.mkdir(parents=True, exist_ok=True)
    def _file_path(self, ticker: str, interval: int) -> Path:
        return self._base / f"{ticker}_{interval}m.parquet"
    def save(self, frame: pd.DataFrame, ticker: str, interval: int) -> Path:
        path = self._file_path(ticker, interval)
        frame.to_parquet(path, index=False)
        logger.info("Сохранено %s строк в %s", len(frame), path)
        return path
    def load(self, ticker: str, interval: int) -> pd.DataFrame:
        path = self._file_path(ticker, interval)
        if not path.exists():
            return pd.DataFrame()
        return pd.read_parquet(path)