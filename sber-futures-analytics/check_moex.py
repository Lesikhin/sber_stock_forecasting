import requests

# URL для ФЬЮЧЕРСА на акции Сбербанка (контракт на март 2024)
url = "https://iss.moex.com/iss/engines/futures/markets/forts/securities/SR-3.24/candles.json"

params = {
    "interval": 24,          # 24 = дневные свечи
    "from": "2024-01-01", 
    "till": "2024-01-31", 
    "start": 0
}

r = requests.get(url, params=params, timeout=30)
data = r.json()

print("Колонки:", data["candles"]["columns"])
print("Всего строк:", len(data["candles"]["data"]))

for row in data["candles"]["data"][:5]:
    print(row)