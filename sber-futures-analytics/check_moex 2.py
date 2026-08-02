import requests
import pandas as pd

# 1. Получаем список всех фьючерсов на Сбербанк
print("🔍 Получаю список фьючерсов на Сбербанк...")
url = "https://iss.moex.com/iss/engines/futures/markets/forts/securities.json"
params = {"iss.meta": "off"}

r = requests.get(url, params=params)
data = r.json()

df_securities = pd.DataFrame(
    data["securities"]["data"], 
    columns=data["securities"]["columns"]
)

# Фильтруем контракты на Сбербанк
sber_contracts = df_securities[
    (df_securities["ASSETCODE"] == "SBER") | 
    (df_securities["SECID"].str.startswith("SR", na=False))
].copy()

sber_contracts["exp_date"] = pd.to_datetime(sber_contracts["LASTTRADEDATE"], errors="coerce")
sber_contracts = sber_contracts.dropna(subset=["exp_date"])
sber_contracts = sber_contracts[sber_contracts["exp_date"].dt.year >= 2022]
sber_contracts = sber_contracts.sort_values("exp_date")

print(f"✅ Найдено контрактов с 2022 года: {len(sber_contracts)}")
for _, row in sber_contracts.iterrows():
    print(f"   {row['SECID']:8s} | экспирация: {row['exp_date'].date()}")

# 2. Функции для загрузки данных
def get_candles(secid, from_date, till_date):
    """Загружает свечи"""
    url = f"https://iss.moex.com/iss/engines/futures/markets/forts/securities/{secid}/candles.json"
    params = {
        "from": from_date,
        "till": till_date,
        "interval": 24,
        "iss.meta": "off"
    }
    r = requests.get(url, params=params)
    res = r.json()["candles"]
    if not res["data"]:
        return pd.DataFrame()
    df = pd.DataFrame(res["data"], columns=res["columns"])
    df["begin"] = pd.to_datetime(df["begin"])
    return df

def get_history_data(secid, from_date, till_date):
    """Загружает исторические данные (включая открытый интерес)"""
    url = f"https://iss.moex.com/iss/history/engines/futures/markets/forts/securities/{secid}.json"
    params = {
        "from": from_date,
        "till": till_date,
        "iss.meta": "off"
    }
    r = requests.get(url, params=params)
    data = r.json()
    
    # В истории есть несколько блоков данных, нам нужен 'history'
    if "history" in data and data["history"]["data"]:
        df = pd.DataFrame(data["history"]["data"], columns=data["history"]["columns"])
        df["TRADEDATE"] = pd.to_datetime(df["TRADEDATE"])
        return df
    return pd.DataFrame()

# 3. Загружаем данные по всем контрактам
print("\n📥 Загружаю данные по контрактам...")
contract_data = []

for _, row in sber_contracts.iterrows():
    secid = row["SECID"]
    exp_date = row["exp_date"]
    from_date = "2022-01-01"
    till_date = exp_date.strftime("%Y-%m-%d")
    
    print(f"\n   Загружаю {secid}...")
    
    # Загружаем свечи
    df_candles = get_candles(secid, from_date, till_date)
    if df_candles.empty:
        print(f"      ⚠️ Нет свечей")
        continue
    
    # Загружаем историю (с открытым интересом)
    df_history = get_history_data(secid, from_date, till_date)
    
    if not df_history.empty and "OPENINTEREST" in df_history.columns:
        # Объединяем свечи и открытый интерес по дате
        df_candles = df_candles.merge(
            df_history[["TRADEDATE", "OPENINTEREST"]],
            left_on="begin",
            right_on="TRADEDATE",
            how="left"
        )
        df_candles = df_candles.drop(columns=["TRADEDATE"])
        print(f"      ✅ Свечи: {len(df_candles)}, открытый интерес: загружен")
    else:
        df_candles["OPENINTEREST"] = None
        print(f"      ⚠️ Свечи: {len(df_candles)}, открытый интерес: недоступен")
    
    df_candles["contract"] = secid
    contract_data.append(df_candles)

if not contract_data:
    print("\n❌ Данные не найдены")
    exit()

# 4. Склеиваем с бэк-аджастментом
print("\n🔧 Применяю бэк-аджастмент...")
continuous_dfs = []
cumulative_adjustment = 0.0

for i in range(len(contract_data)):
    df = contract_data[i].copy()
    
    # Применяем корректировку к ценам (но НЕ к объему и открытому интересу)
    if cumulative_adjustment != 0:
        for col in ["open", "high", "low", "close"]:
            df[col] = df[col] + cumulative_adjustment
    
    # Вычисляем гэп
    if i < len(contract_data) - 1:
        last_close = df["close"].iloc[-1]
        next_first_close = contract_data[i + 1]["close"].iloc[0]
        gap = next_first_close - last_close
        
        cur_sec = contract_data[i]["contract"].iloc[0]
        next_sec = contract_data[i + 1]["contract"].iloc[0]
        print(f"   {cur_sec} → {next_sec}: гэп = {gap:+.2f}")
        
        cumulative_adjustment -= gap
    
    continuous_dfs.append(df)

# 5. Финальная сборка
continuous = pd.concat(continuous_dfs, ignore_index=True)
continuous = continuous.sort_values("begin").drop_duplicates(subset=["begin"])

print(f"\n🎉 Готово! Склеенный ряд:")
print(f"   Период: {continuous['begin'].min().date()} — {continuous['begin'].max().date()}")
print(f"   Всего торговых дней: {len(continuous)}")
print(f"\n📊 Последние 10 записей:")
cols_to_show = ["begin", "open", "close", "volume", "OPENINTEREST", "contract"]
cols_to_show = [c for c in cols_to_show if c in continuous.columns]
print(continuous[cols_to_show].tail(10))

# Сохраняем
output_file = "sber_futures_with_oi_2022_2026.csv"
continuous.to_csv(output_file, index=False)
print(f"\n💾 Данные сохранены в файл: {output_file}")