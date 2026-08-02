import requests
import pandas as pd
import logging
import os

# Настройка логирования для вывода в консоль
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def fetch_moex_data(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    """
    Загружает дневные свечи с MOEX ISS API для указанного тикера и периода.
    
    Args:
        ticker (str): Тикер ценной бумаги (например, 'SBER', 'GAZP').
        start_date (str): Дата начала в формате YYYY-MM-DD.
        end_date (str): Дата окончания в формате YYYY-MM-DD.
        
    Returns:
        pd.DataFrame: DataFrame с колонками date, open, high, low, close, volume.
                      Возвращает пустой DataFrame в случае ошибки.
    """
    # Формируем URL для запроса дневных свечей (interval=24)
    url = (
        f"https://iss.moex.com/iss/engines/stock/markets/shares/"
        f"securities/{ticker}/candles.json?from={start_date}&till={end_date}&interval=24"
    )
    
    logging.info(f"Отправка запроса к MOEX ISS: {url}")
    
    try:
        # Делаем запрос с таймаутом 10 секунд
        response = requests.get(url, timeout=10)
        response.raise_for_status() # Вызовет ошибку, если статус код не 200
        
        data_json = response.json()
        
        # Проверяем, есть ли данные в ответе
        if 'candles' not in data_json or not data_json['candles']['data']:
            logging.warning(f"Данные для тикера {ticker} за указанный период не найдены.")
            return pd.DataFrame()
        
        # Извлекаем названия колонок и сами данные
        columns = [col[0] for col in data_json['candles']['columns']]
        rows = data_json['candles']['data']
        
        # Создаем DataFrame
        df = pd.DataFrame(rows, columns=columns)
        
        # Приводим типы данных и переименовываем колонки для удобства
        df['date'] = pd.to_datetime(df['begin'])
        df = df.rename(columns={'value': 'close'})
        
        # Оставляем только нужные колонки и сортируем по дате
        df = df[['date', 'open', 'high', 'low', 'close', 'volume']].copy()
        df = df.sort_values('date').reset_index(drop=True)
        
        logging.info(f"Успешно загружено {len(df)} строк данных.")
        return df
        
    except requests.exceptions.Timeout:
        logging.error("Превышено время ожидания ответа от сервера MOEX.")
        return pd.DataFrame()
    except requests.exceptions.RequestException as e:
        logging.error(f"Ошибка сети или HTTP-ошибка: {e}")
        return pd.DataFrame()
    except Exception as e:
        logging.error(f"Непредвиденная ошибка при обработке данных: {e}")
        return pd.DataFrame()

def main():
    """
    Главная функция тестирования. Загружает данные, выводит их на экран 
    и сохраняет в CSV-файл.
    """
    # Параметры для теста
    TICKER = "SBER"
    START_DATE = "2023-01-01"
    END_DATE = "2023-10-01"
    OUTPUT_FILE = "test_sber_data.csv"
    
    logging.info(f"Начало тестирования загрузки данных для {TICKER}...")
    
    # Загрузка данных
    df = fetch_moex_data(TICKER, START_DATE, END_DATE)
    
    # Проверка результата
    if not df.empty:
        print("\n" + "="*50)
        print("ПЕРВЫЕ 5 СТРОК ЗАГРУЖЕННЫХ ДАННЫХ:")
        print("="*50)
        print(df.head())
        print("\n" + "="*50)
        print("ИНФОРМАЦИЯ О DataFrame:")
        print("="*50)
        print(df.info())
        
        # Сохранение в CSV для ручной проверки
        df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8-sig')
        logging.info(f"Данные успешно сохранены в файл: {os.path.abspath(OUTPUT_FILE)}")
    else:
        logging.error("Не удалось получить данные. Проверьте тикер и даты, или попробуйте позже.")

if __name__ == '__main__':
    main()