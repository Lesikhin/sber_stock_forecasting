"""Загрузчик исторических котировок с MOEX ISS.
Работает через публичный ISS API. Постранично выкачивает свечи
за указанный период и приводит их к единому табличному виду.
Для фьючерсов дополнительно сохраняется открытый интерес (openposition).
"""
from __future__ import annotations
import logging
import time
from datetime import date, datetime
from typing import Iterator
import pandas as pd
import requests
from src.data.config_loader import AppConfig
logger = logging.getLogger(__name__)
# ISS отдаёт данные порциями; за один запрос приходит ограниченное число строк.
_ISS_PAGE_LIMIT = 500
_REQUEST_TIMEOUT = 30
_RETRY_ATTEMPTS = 3
_RETRY_PAUSE = 2.0
class MoexDataLoader:
    """Клиент для выгрузки свечей срочного рынка MOEX."""
    _BASE_URL = "https://iss.moex.com/iss"
    def __init__(self, config: AppConfig, session: requests.Session | None = None) -> None:
        self._cfg = config
        # Переиспользуем сессию, чтобы не открывать соединение на каждый запрос.
        self._http = session or requests.Session()
        self._http.headers.update({"User-Agent": "sber-futures-analytics/1.0"})
    def _candles_endpoint(self) -> str:
        instr = self._cfg.instrument
        return (
            f"{self._BASE_URL}/engines/{instr.engine}/markets/{instr.market}"
            f"/securities/{instr.ticker}/candles.json"
        )
    def _request_page(self, params: dict) -> dict:
        """Выполняет один запрос к ISS с несколькими попытками при сбое сети."""
        last_error: Exception | None = None
        for attempt in range(1, _RETRY_ATTEMPTS + 1):
            try:
                response = self._http.get(
                    self._candles_endpoint(),
                    params=params,
                    timeout=_REQUEST_TIMEOUT,
                )
                response.raise_for_status()
                return response.json()
            except requests.RequestException as exc:
                last_error = exc
                logger.warning(
                    "Ошибка запроса к ISS (попытка %s/%s): %s",
                    attempt, _RETRY_ATTEMPTS, exc,
                )
                time.sleep(_RETRY_PAUSE * attempt)
        # Если все попытки исчерпаны — пробрасываем последнюю ошибку выше.
        raise ConnectionError("Не удалось получить данные с MOEX ISS") from last_error
    def _iterate_pages(self, interval: int, date_from: str, date_till: str) -> Iterator[pd.DataFrame]:
        """Генератор страниц свечей за период [date_from, date_till]."""
        start = 0
        while True:
            payload = self._request_page(
                {
                    "interval": interval,
                    "from": date_from,
                    "till": date_till,
                    "start": start,
                }
            )
            block = payload.get("candles", {})
            rows = block.get("data", [])
            if not rows:
                break
            columns = block["columns"]
            yield pd.DataFrame(rows, columns=columns)
            # Сдвигаем курсор; если пришло меньше лимита — это была последняя страница.
            start += len(rows)
            if len(rows) < _ISS_PAGE_LIMIT:
                break
    def load_candles(
        self,
        interval: int,
        date_from: str | None = None,
        date_till: str | None = None,
    ) -> pd.DataFrame:
        """Загружает свечи заданного интервала за период.
        :param interval: код интервала ISS (1, 5, 10, 60, 24, 7).
        :param date_from: начальная дата YYYY-MM-DD, по умолчанию из конфига.
        :param date_till: конечная дата, по умолчанию сегодня.
        :return: DataFrame с колонками open, close, high, low, value,
                 volume, begin, end и (для фьючерсов) openposition.
        """
        date_from = date_from or self._cfg.data.history_start
        date_till = date_till or date.today().isoformat()
        logger.info(
            "Загрузка %s: интервал=%s, период %s — %s",
            self._cfg.instrument.ticker, interval, date_from, date_till,
        )
        pages = list(self._iterate_pages(interval, date_from, date_till))
        if not pages:
            logger.warning("MOEX вернул пустой результат для заданных параметров")
            return pd.DataFrame()
        frame = pd.concat(pages, ignore_index=True)
        return self._normalize(frame)
    @staticmethod
    def _normalize(frame: pd.DataFrame) -> pd.DataFrame:
        """Приводит типы и убирает дубликаты по времени открытия свечи."""
        frame = frame.copy()
        for column in ("begin", "end"):
            if column in frame.columns:
                frame[column] = pd.to_datetime(frame[column])
        numeric_cols = ["open", "close", "high", "low", "value", "volume", "openposition"]
        for column in numeric_cols:
            if column in frame.columns:
                frame[column] = pd.to_numeric(frame[column], errors="coerce")
        # Одна и та же свеча может прийти на стыке страниц — оставляем уникальные.
        frame = frame.drop_duplicates(subset=["begin"]).sort_values("begin")
        return frame.reset_index(drop=True)