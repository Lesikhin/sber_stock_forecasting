import requests
import json

def debug_moex():
    # Пробуем запросить последние 10 свечей (это самый надежный и быстрый запрос)
    url = "https://iss.moex.com/iss/engines/stock/markets/shares/securities/SBER/candles.json?interval=24&limit=10"
    
    print(f"Запрос к: {url}\n")
    
    try:
        response = requests.get(url, timeout=10)
        print(f"Статус код HTTP: {response.status_code}\n")
        
        # Выводим первые 1000 символов сырого ответа
        print("Сырой ответ от сервера (первые 1000 символов):")
        print("-" * 50)
        print(response.text[:1000])
        print("-" * 50)
        
        # Попробуем распарсить как JSON, чтобы посмотреть структуру
        try:
            data = response.json()
            print("\nКлючи верхнего уровня в JSON:")
            print(list(data.keys()))
            
            if 'candles' in data:
                print("\nКлючи внутри 'candles':")
                print(list(data['candles'].keys()))
                
                if 'columns' in data['candles']:
                    print("\nНазвания колонок, которые вернула биржа:")
                    # Структура MOEX: [['имя_колонки', тип_данных], ...]
                    col_names = [col[0] for col in data['candles']['columns']]
                    print(col_names)
                    
        except json.JSONDecodeError:
            print("\nОтвет не является валидным JSON (возможно, HTML-страница ошибки).")
            
    except Exception as e:
        print(f"Критическая ошибка при запросе: {e}")

if __name__ == '__main__':
    debug_moex()