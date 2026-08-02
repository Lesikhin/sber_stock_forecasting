import requests
import pandas as pd
import logging
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def fetch_moex_data(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    url = (
        f"https://iss.moex.com/iss/engines/stock/markets/shares/"
        f"securities/{ticker}/candles.json?from={start_date}&till={end_date}&interval=24"
    )
    
    logging.info(f"Отправка запроса к MOEX ISS...")
    
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        data_json = response.json()
        
        if 'candles' not in data_json or not data_json['candles'].get('data'):
            logging.warning("Данные не найдены.")
            return pd.DataFrame()
        
        # ИСПРАВЛЕНИЕ: columns - это уже плоский список строк
        columns = data_json['candles']['columns']
        rows = data_json['candles']['data']
        
        df = pd.DataFrame(rows, columns=columns)
        
        # MOEX возвращает 'value' как оборот в рублях, а 'close' как цену закрытия.
        # Нам нужны стандартные названия колонок для нашего пайплайна.
        df['date'] = pd.to_datetime(df['begin'])
        df = df.rename(columns={'value': 'turnover'}) # Переименуем, чтобы не путать с close
        
        # Оставляем только нужные колонки в правильном порядке
        df = df[['date', 'open', 'high', 'low', 'close', 'volume']].copy()
        df = df.sort_values('date').reset_index(drop=True)
        
        logging.info(f"Успешно загружено {len(df)} строк данных.")
        return df
        
    except Exception as e:
        logging.error(f"Ошибка: {e}")
        return pd.DataFrame()

def main():
    df = fetch_moex_data("SBER", "2023-01-01", "2023-10-01")
    
    if not df.empty:
        print("\n" + "="*50)
        print("ПЕРВЫЕ 5 СТРОК:")
        print("="*50)
        print(df.head())
        print("\n" + "="*50)
        print("ТИПЫ ДАННЫХ:")
        print("="*50)
        print(df.dtypes)
        
        df.to_csv("test_sber_data.csv", index=False, encoding='utf-8-sig')
        logging.info(f"Данные сохранены в: test_sber_data.csv")
    else:
        logging.error("Данные не получены.")

if __name__ == '__main__':
    main()