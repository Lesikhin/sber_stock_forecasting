import requests
import pandas as pd

url = "https://iss.moex.com/iss/engines/futures/markets/forts/securities.json"
params = {"iss.meta": "off"}

r = requests.get(url, params=params)
data = r.json()

# Посмотрим структуру ответа
print("Ключи верхнего уровня:", data.keys())
print("\nКлючи в 'securities':", data["securities"].keys())
print("\nКолонки:", data["securities"]["columns"])
print("\nПервые 3 строки данных:")
for i, row in enumerate(data["securities"]["data"][:3]):
    print(f"Строка {i}: {row}")