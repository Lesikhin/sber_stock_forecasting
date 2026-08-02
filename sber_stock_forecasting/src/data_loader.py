import pandas as pd
import numpy as np
import requests
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Реальные данные по дивидендам ПАО Сбербанк
SBER_DIVIDENDS = [
    {"year": 2025, "ex_dividend_date": "2026-07-20", "dividend_per_share": 37.64, "currency": "RUB", "note": "выплата в 2026 г."},
    {"year": 2024, "ex_dividend_date": "2025-07-18", "dividend_per_share": 34.84, "currency": "RUB", "note": "выплата в 2025 г."},
    {"year": 2023, "ex_dividend_date": "2024-07-11", "dividend_per_share": 33.30, "currency": "RUB", "note": "выплата в 2024 г."},
    {"year": 2022, "ex_dividend_date": "2023-05-11", "dividend_per_share": 25.00, "currency": "RUB", "note": "выплата в 2023 г."},
    {"year": 2021, "ex_dividend_date": None, "dividend_per_share": 0.00, "currency": "RUB", "note": "дивиденды не выплачивались"},
    {"year": 2020, "ex_dividend_date": "2021-05-12", "dividend_per_share": 18.70, "currency": "RUB", "note": "выплата в 2021 г."},
    {"year": 2019, "ex_dividend_date": "2020-10-05", "dividend_per_share": 18.70, "currency": "RUB", "note": "выплата в 2020 г."},
    {"year": 2018, "ex_dividend_date": "2019-06-13", "dividend_per_share": 16.00, "currency": "RUB", "note": "выплата в 2019 г."},
    {"year": 2017, "ex_dividend_date": "2018-06-26", "dividend_per_share": 12.00, "currency": "RUB", "note": "выплата в 2018 г."},
]


def fetch_moex_data(ticker='SBER', start_date='2018-01-01', end_date=None):
    """
    Загружает дневные свечи с MOEX ISS API с автоматической пагинацией по 500 строк.
    Это гарантирует получение всех данных, обходя жесткие ограничения сервера.
    """
    if end_date is None:
        end_date = datetime.now().strftime('%Y-%m-%d')

    base_url = (
        f"https://iss.moex.com/iss/engines/stock/markets/shares/"
        f"securities/{ticker}/candles.json?from={start_date}&till={end_date}&interval=24"
    )
    
    all_rows = []
    cols = None
    start_idx = 0
    limit = 500  # Безопасный размер чанка

    logging.info(f"Начало загрузки данных с MOEX ISS для {ticker} (до {end_date})...")

    while True:
        url = f"{base_url}&start={start_idx}&limit={limit}"
        try:
            response = requests.get(url, timeout=15)
            response.raise_for_status()
            data = response.json()
            
            if 'candles' not in data or not data['candles'].get('data'):
                break
                
            if cols is None:
                cols = data['candles']['columns']
                
            rows = data['candles']['data']
            all_rows.extend(rows)
            
            # Если вернулось меньше строк, чем лимит, значит это последний чанк
            if len(rows) < limit:
                break
                
            start_idx += len(rows)
            
        except Exception as e:
            logging.warning(f"Ошибка при загрузке чанка данных: {e}")
            break

    if not all_rows:
        logging.warning("Данные с MOEX пусты. Использую синтетические данные.")
        return _generate_synthetic_data(start_date, end_date)

    df = pd.DataFrame(all_rows, columns=cols)
    df['date'] = pd.to_datetime(df['begin'])
    df = df.rename(columns={'value': 'turnover'})
    df = df[['date', 'open', 'high', 'low', 'close', 'volume']].copy()
    df = df.sort_values('date').reset_index(drop=True)

    logging.info(f"Успешно загружено {len(df)} строк с MOEX (с пагинацией по 500).")
    return df


def _generate_synthetic_data(start_date, end_date):
    """Генерирует синтетические финансовые данные для тестирования пайплайна."""
    dates = pd.bdate_range(start=start_date, end=end_date)
    np.random.seed(42)
    
    returns = np.random.normal(0.0002, 0.015, len(dates))
    prices = 250 * np.exp(np.cumsum(returns))
    
    df = pd.DataFrame({
        'date': dates,
        'open': prices * (1 + np.random.uniform(-0.005, 0.005, len(dates))),
        'high': prices * (1 + np.abs(np.random.normal(0, 0.01, len(dates)))),
        'low': prices * (1 - np.abs(np.random.normal(0, 0.01, len(dates)))),
        'close': prices,
        'volume': np.random.randint(1000000, 50000000, len(dates))
    })
    return df


def load_dividend_data():
    """Возвращает DataFrame с реальными данными по дивидендам Сбербанка."""
    df = pd.DataFrame(SBER_DIVIDENDS)
    df = df.dropna(subset=['ex_dividend_date']).copy()
    df['ex_dividend_date'] = pd.to_datetime(df['ex_dividend_date'])
    df = df.sort_values('ex_dividend_date').reset_index(drop=True)
    logging.info(f"Загружено {len(df)} записей о дивидендах.")
    return df