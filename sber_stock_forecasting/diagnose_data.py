import requests
import pandas as pd
from datetime import datetime

def diagnose_moex():
    """
    Диагностический скрипт для проверки, какие реально данные возвращает MOEX ISS API.
    Показывает первую и последнюю дату, а также общее количество строк.
    """
    ticker = "SBER"
    start_date = "2018-01-01"
    end_date = datetime.now().strftime('%Y-%m-%d')
    
    url = (
        f"https://iss.moex.com/iss/engines/stock/markets/shares/"
        f"securities/{ticker}/candles.json?from={start_date}&till={end_date}&interval=24"
    )
    
    print(f"Запрос к MOEX ISS API:")
    print(f"  Тикер: {ticker}")
    print(f"  Период: {start_date} - {end_date}")
    print(f"  URL: {url}\n")
    
    response = requests.get(url, timeout=15)
    data = response.json()
    
    cols = data['candles']['columns']
    rows = data['candles']['data']
    
    print(f"Получено строк: {len(rows)}")
    
    if len(rows) > 0:
        df = pd.DataFrame(rows, columns=cols)
        df['date'] = pd.to_datetime(df['begin'])
        
        print(f"Первая дата: {df['date'].min()}")
        print(f"Последняя дата: {df['date'].max()}")
        print(f"\nПоследние 5 дат в данных:")
        print(df['date'].sort_values(ascending=False).head().to_string(index=False))
        
        # Проверим, есть ли данные за 2024-2026 годы
        recent = df[df['date'] >= '2024-01-01']
        print(f"\nСтрок с 2024-01-01: {len(recent)}")
        if len(recent) > 0:
            print(f"Диапазон: {recent['date'].min()} - {recent['date'].max()}")
        else:
            print("ВНИМАНИЕ: MOEX не вернул данные после 2024-01-01!")
            print("Это может быть ограничение API или проблема с тикером.")

if __name__ == '__main__':
    diagnose_moex()