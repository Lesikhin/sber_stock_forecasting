import logging
import time
from datetime import timedelta

import pandas as pd
import requests

logger = logging.getLogger(__name__)
BASE_URL = "https://iss.moex.com/iss"
REQUEST_TIMEOUT = 30
RETRY_ATTEMPTS = 3
RETRY_PAUSE = 2.0
PAGE_LIMIT = 500

def _safe_get(url, params):
    """Выполняет GET-запрос к ISS с повторными попытками при сбоях сети."""
    last_error = None
    
    for attempt in range(1, RETRY_ATTEMPTS + 1):
        try:
            response = requests.get(url, params=params, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            last_error = exc
            logger.warning(
                "Сбой запроса, попытка %s из %s: %s", 
                attempt, RETRY_ATTEMPTS, exc
            )
            time.sleep(RETRY_PAUSE * attempt)
    
    # Если все попытки исчерпаны — выбрасываем исключение
    raise ConnectionError("Не удалось получить ответ от MOEX ISS") from last_error
def _third_thursday(year, month):
    """Возвращает дату третьего четверга месяца — типовой день экспирации."""
    first_day = pd.Timestamp(year=year, month=month, day=1)
    # Понедельник это 0, четверг это 3. Считаем смещение до первого четверга.
    offset = (3 - first_day.weekday()) % 7
    first_thursday = first_day + timedelta(days=offset)
    return first_thursday + timedelta(weeks=2)
def fetch_contracts(prefix="SR", year_from=2022, year_to=None):
    """Генерирует квартальные коды контрактов и их даты экспирации.
    Коды строятся по правилу биржи: префикс инструмента, буква месяца
    исполнения и последняя цифра года. Квартальные месяцы: март, июнь,
    сентябрь, декабрь. Справочник действующих инструментов не используется,
    так как истёкшие контракты в нём отсутствуют.
    """
    # Буквенные коды месяцев исполнения для квартальных фьючерсов.
    month_codes = {3: "H", 6: "M", 9: "U", 12: "Z"}
    if year_to is None:
        year_to = pd.Timestamp.today().year
    records = []
    for year in range(year_from, year_to + 1):
        for month, letter in month_codes.items():
            secid = f"{prefix}{letter}{year % 10}"
            exp_date = _third_thursday(year, month)
            records.append({"SECID": secid, "exp_date": exp_date})
    contracts = pd.DataFrame(records)
    # Отсекаем контракты, экспирация которых ещё не наступила слишком далеко:
    # оставляем всё вплоть до ближайшего будущего квартала.
    horizon = pd.Timestamp.today() + timedelta(days=120)
    contracts = contracts[contracts["exp_date"] <= horizon]
    return contracts.sort_values("exp_date").reset_index(drop=True)
def fetch_candles(secid, date_from, date_till, interval=24):
    """Загружает дневные свечи одного контракта с постраничным листанием."""
    url = f"{BASE_URL}/engines/futures/markets/forts/securities/{secid}/candles.json"
    frames = []
    start = 0
    while True:
        payload = _safe_get(
            url,
            {
                "from": date_from,
                "till": date_till,
                "interval": interval,
                "start": start,
                "iss.meta": "off",
            },
        )
        block = payload["candles"]
        rows = block["data"]
        if not rows:
            break
        frames.append(pd.DataFrame(rows, columns=block["columns"]))
        start += len(rows)
        if len(rows) < PAGE_LIMIT:
            break
    if not frames:
        return pd.DataFrame()
    candles = pd.concat(frames, ignore_index=True)
    candles["begin"] = pd.to_datetime(candles["begin"])
    return candles
def fetch_open_interest(secid, date_from, date_till):
    """Достаёт открытый интерес из дневной истории контракта."""
    url = f"{BASE_URL}/history/engines/futures/markets/forts/securities/{secid}.json"
    payload = _safe_get(url, {"from": date_from, "till": date_till, "iss.meta": "off"})
    block = payload.get("history", {})
    rows = block.get("data", [])
    if not rows:
        return pd.DataFrame()
    history = pd.DataFrame(rows, columns=block["columns"])
    if "OPENINTEREST" not in history.columns:
        return pd.DataFrame()
    history["TRADEDATE"] = pd.to_datetime(history["TRADEDATE"])
    return history[["TRADEDATE", "OPENINTEREST"]]
def build_continuous(prefix="SR", year_from=2022, global_start="2022-01-01"):
    """Собирает непрерывный склеенный ряд с бэк-аджастментом цен.
    Каждый контракт берётся только за свой активный отрезок: от экспирации
    предыдущего контракта до собственной экспирации. Это исключает
    перекрытие периодов и делает расчёт гэпов на стыках корректным.
    """
    contracts = fetch_contracts(prefix=prefix, year_from=year_from)
    logger.info("Найдено контрактов: %s", len(contracts))
    for _, row in contracts.iterrows():
        logger.info("Контракт %s, экспирация %s", row["SECID"], row["exp_date"].date())
    collected = []
    previous_exp = pd.Timestamp(global_start)
    for _, row in contracts.iterrows():
        secid = row["SECID"]
        exp_date = row["exp_date"]
        date_from = previous_exp.strftime("%Y-%m-%d")
        date_till = exp_date.strftime("%Y-%m-%d")
        candles = fetch_candles(secid, date_from, date_till)
        if candles.empty:
            previous_exp = exp_date + timedelta(days=1)
            continue
        oi = fetch_open_interest(secid, date_from, date_till)
        if not oi.empty:
            candles["day"] = candles["begin"].dt.normalize()
            oi = oi.rename(columns={"TRADEDATE": "day"})
            candles = candles.merge(oi, on="day", how="left")
            candles = candles.drop(columns=["day"])
            candles = candles.rename(columns={"OPENINTEREST": "openposition"})
        else:
            candles["openposition"] = pd.NA
        candles["contract"] = secid
        collected.append(candles)
        logger.info(
            "Контракт %s: свечей %s за период %s — %s",
            secid, len(candles), date_from, date_till,
        )
        previous_exp = exp_date + timedelta(days=1)
    if not collected:
        logger.error("Не удалось собрать ни одного контракта")
        return pd.DataFrame()
    adjusted = []
    cumulative = 0.0
    # Считаем гэпы на стыках по исходным ценам, без применённой корректировки.
    # Гэп это разница между первой ценой открытия следующего контракта
    # и последней ценой закрытия текущего.
    gaps = []
    for i in range(len(collected) - 1):
        cur_last_close = collected[i]["close"].iloc[-1]
        next_first_close = collected[i + 1]["close"].iloc[0]
        gap = next_first_close - cur_last_close
        gaps.append(gap)
        logger.info(
            "Стык %s -> %s, гэп %.2f",
            collected[i]["contract"].iloc[0],
            collected[i + 1]["contract"].iloc[0],
            gap,
        )
    # Сдвиг для каждого контракта это сумма всех гэпов, возникших после него.
    # Самый новый контракт не сдвигается, история подтягивается к нему.
    adjusted = []
    for i, frame in enumerate(collected):
        frame = frame.copy()
        shift = sum(gaps[i:])  # сумма гэпов на всех последующих стыках
        if shift != 0.0:
            for col in ("open", "high", "low", "close"):
                frame[col] = frame[col] + shift
        adjusted.append(frame)
    continuous = pd.concat(adjusted, ignore_index=True)
    continuous = continuous.sort_values("begin").drop_duplicates(subset=["begin"]).reset_index(drop=True)
    logger.info(
        "Склеенный ряд готов: период %s — %s, дней %s",
        continuous["begin"].min().date(),
        continuous["begin"].max().date(),
        len(continuous),
    )
    return continuous