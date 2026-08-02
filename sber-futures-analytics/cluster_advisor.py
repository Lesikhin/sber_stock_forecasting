import os
import json
import time
import glob
from datetime import datetime
import pandas as pd

DATA_DIR = "data"
INSTRUMENTS = ["RIU6", "BRQ6", "SiU6", "SRU6"]

BAR_SECONDS = 300 # длительность бара в секундах (5 минут)
MA_PERIOD = 20 # период скользящей средней по барам
RSI_PERIOD = 14 # период индикатора перекупленности
DELTA_LOOKBACK = 10 # сколько последних баров берём для нормы дельты
DELTA_STRONG_MULT = 1.8 # во сколько раз дельта должна превышать среднюю
CLOSE_POS_THRESHOLD = 0.66 # доля диапазона бара для “закрытия в верхней части”
ABSORPTION_BARS = 3 # сколько баров смотрим на признак поглощения
REFRESH_SECONDS = 5 # период обновления консоли

def load_trades(ticker):
    """Читает все jsonl файлы обезличенных сделок по тикеру за сегодня."""
    today = datetime.now().strftime("%Y-%m-%d")
    pattern = os.path.join(DATA_DIR, "allTrades_" + ticker + "_" + today + ".jsonl")
    files = glob.glob(pattern)
    
    if not files:
        return pd.DataFrame()
    
    rows = []
    for path in files:
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        except OSError:
            continue
    
    if not rows:
        return pd.DataFrame()
    
    df = pd.DataFrame(rows)
    df = df.dropna(subset=["timestamp", "price", "volume", "side"])
    df["timestamp"] = df["timestamp"].astype("int64")
    df["price"] = df["price"].astype(float)
    df["volume"] = df["volume"].astype(float)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df

def build_bars(df):
    """Строит пятиминутные бары с дельтой и точкой максимального объёма."""
    if df.empty:
        return pd.DataFrame()

    # Метка бара это округление времени вниз до 5 минут.
    df = df.copy()
    df["bar_id"] = (df["timestamp"] // 1000 // BAR_SECONDS) * BAR_SECONDS
    
    bars = []
    for bar_id, g in df.groupby("bar_id"):
        buy_vol = g.loc[g["side"] == "Buy", "volume"].sum()
        sell_vol = g.loc[g["side"] == "Sell", "volume"].sum()
        total_vol = g["volume"].sum()
        delta = buy_vol - sell_vol
        
        o = float(g.iloc[0]["price"])
        c = float(g.iloc[-1]["price"])
        h = float(g["price"].max())
        low = float(g["price"].min())
        
        # Точка максимального объёма: цена, на которой прошло больше всего контрактов.
        vol_by_price = g.groupby("price")["volume"].sum()
        poc = float(vol_by_price.idxmax())
        
        # Положение закрытия внутри диапазона бара, от 0 (низ) до 1 (верх).
        rng = h - low
        close_pos = (c - low) / rng if rng > 0 else 0.5
        
        bars.append({
            "bar_id": bar_id,
            "time": datetime.fromtimestamp(bar_id).strftime("%H:%M"),
            "open": o,
            "high": h,
            "low": low,
            "close": c,
            "volume": total_vol,
            "buy_vol": buy_vol,
            "sell_vol": sell_vol,
            "delta": delta,
            "poc": poc,
            "close_pos": close_pos,
        })
        
    bars_df = pd.DataFrame(bars).sort_values("bar_id").reset_index(drop=True)
    bars_df["cum_delta"] = bars_df["delta"].cumsum()
    
    return bars_df

import pandas as pd

def add_indicators(bars: pd.DataFrame) -> pd.DataFrame:
    """Добавляет скользящую среднюю, RSI и VWAP с тремя сигмами."""
    if bars.empty:
        return bars

    b = bars.copy()
    
    # 1. Скользящая средняя по закрытию баров.
    b["ma"] = b["close"].rolling(window=MA_PERIOD, min_periods=1).mean()
    
    # 2. RSI по закрытию баров.
    delta_close = b["close"].diff()
    gain = delta_close.clip(lower=0)
    loss = -delta_close.clip(upper=0)
    avg_gain = gain.rolling(window=RSI_PERIOD, min_periods=1).mean()
    avg_loss = loss.rolling(window=RSI_PERIOD, min_periods=1).mean()
    rs = avg_gain / avg_loss.replace(0, 1e-9)
    b["rsi"] = 100 - (100 / (1 + rs))
    
    # 3. VWAP нарастающим итогом с начала сессии.
    typical = (b["high"] + b["low"] + b["close"]) / 3
    cum_vol = b["volume"].cumsum()
    cum_tp_vol = (typical * b["volume"]).cumsum()
    b["vwap"] = cum_tp_vol / cum_vol.replace(0, 1e-9)
    
    # 4. Стандартное отклонение цены от VWAP, взвешенное по объёму, нарастающим итогом.
    cum_sq = ((typical - b["vwap"]) ** 2 * b["volume"]).cumsum()
    variance = cum_sq / cum_vol.replace(0, 1e-9)
    sigma = variance ** 0.5
    
    b["vwap_upper1"] = b["vwap"] + sigma
    b["vwap_lower1"] = b["vwap"] - sigma
    b["vwap_upper2"] = b["vwap"] + 2 * sigma
    b["vwap_lower2"] = b["vwap"] - 2 * sigma
    b["vwap_upper3"] = b["vwap"] + 3 * sigma
    b["vwap_lower3"] = b["vwap"] - 3 * sigma
    
    return b

import os
import time
import pandas as pd
from datetime import datetime

# Предполагается, что константы (DELTA_LOOKBACK, DELTA_STRONG_MULT, CLOSE_POS_THRESHOLD, 
# ABSORPTION_BARS) и функции (load_trades, build_bars, add_indicators) определены выше.

def add_phase_filters(bars):
    """Классический ADX по Уайлдеру (период 14) плюс эффективность хода."""
    if bars.empty:
        return bars
    b = bars.copy()
    high = b["high"].values
    low = b["low"].values
    close = b["close"].values
    n = len(b)
    # --- Направленное движение и истинный диапазон (с учётом гэпов) ---
    plus_dm = [0.0] * n
    minus_dm = [0.0] * n
    tr = [0.0] * n
    for i in range(1, n):
        up = high[i] - high[i - 1]
        down = low[i - 1] - low[i]
        plus_dm[i] = up if (up > down and up > 0) else 0.0
        minus_dm[i] = down if (down > up and down > 0) else 0.0
        # истинный диапазон: максимум из трёх вариантов
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1]),
        )
    period = ADX_PERIOD
    # --- Сглаживание Уайлдера: коэффициент 1/period ---
    def wilder_smooth(values):
        out = [0.0] * n
        if n <= period:
            # данных мало, копим простой суммой
            running = 0.0
            for i in range(n):
                running += values[i]
                out[i] = running
            return out
        # первое сглаженное значение = сумма первых period значений
        first = sum(values[1:period + 1])
        out[period] = first
        for i in range(period + 1, n):
            out[i] = out[i - 1] - (out[i - 1] / period) + values[i]
        return out
    sm_plus = wilder_smooth(plus_dm)
    sm_minus = wilder_smooth(minus_dm)
    sm_tr = wilder_smooth(tr)
    plus_di = [0.0] * n
    minus_di = [0.0] * n
    dx = [0.0] * n
    for i in range(n):
        if sm_tr[i] > 0:
            plus_di[i] = 100.0 * sm_plus[i] / sm_tr[i]
            minus_di[i] = 100.0 * sm_minus[i] / sm_tr[i]
        di_sum = plus_di[i] + minus_di[i]
        if di_sum > 0:
            dx[i] = 100.0 * abs(plus_di[i] - minus_di[i]) / di_sum
    # --- ADX = сглаживание Уайлдера по DX ---
    adx = [0.0] * n
    start = 2 * period
    if n > start:
        # первое значение ADX = среднее DX за period
        adx[start] = sum(dx[period + 1:start + 1]) / period
        for i in range(start + 1, n):
            adx[i] = (adx[i - 1] * (period - 1) + dx[i]) / period
    b["adx"] = adx
    b["plus_di"] = plus_di
    b["minus_di"] = minus_di
    # --- Эффективность хода (без изменений) ---
    eff = []
    closes = b["close"].values
    for i in range(n):
        st = max(0, i - EFFICIENCY_WINDOW + 1)
        w = closes[st:i + 1]
        if len(w) < 2:
            eff.append(0.0)
            continue
        net = abs(w[-1] - w[0])
        path = sum(abs(w[k] - w[k - 1]) for k in range(1, len(w)))
        eff.append(net / path if path > 0 else 0.0)
    b["efficiency"] = eff
    b["trend_phase"] = (b["adx"] >= ADX_THRESHOLD) & (b["efficiency"] >= EFFICIENCY_THRESHOLD)
    return b

def make_signal(bars: pd.DataFrame) -> dict:
    """Возвращает словарь с рекомендацией и её обоснованием."""
    if bars.empty or len(bars) < 3:
        return {
            "signal": "НЕТ ДАННЫХ",
            "reasons": ["Недостаточно баров для анализа"],
            "price": None,
        }

    last = bars.iloc[-1]
    price = last["close"]
    reasons = []

    # --- Слой 1: контекст и фильтр направления ---
    above_ma = price > last["ma"]
    above_vwap = price > last["vwap"]
    cum_delta_pos = last["cum_delta"] > 0
    long_context = above_ma and above_vwap and cum_delta_pos
    short_context = (not above_ma) and (not above_vwap) and (not cum_delta_pos)

    # --- Слой 2: триггер по кластеру ---
    recent = bars.iloc[-(DELTA_LOOKBACK + 1) : -1]
    avg_abs_delta = recent["delta"].abs().mean() if not recent.empty else 0.0
    strong_up = last["delta"] > 0 and abs(last["delta"]) > avg_abs_delta * DELTA_STRONG_MULT
    strong_down = last["delta"] < 0 and abs(last["delta"]) > avg_abs_delta * DELTA_STRONG_MULT
    close_high = last["close_pos"] >= CLOSE_POS_THRESHOLD
    close_low = last["close_pos"] <= (1 - CLOSE_POS_THRESHOLD)

    # --- Слой 3: подтверждение индикаторами (RSI и сигмы VWAP) ---
    rsi = last["rsi"]
    overbought = rsi > 70 or price >= last["vwap_upper3"]
    oversold = rsi < 30 or price <= last["vwap_lower3"]

    # --- Слой 4: отсев поглощения ---
    absorb = bars.iloc[-ABSORPTION_BARS:]
    # Сильная суммарная дельта вверх, а цена почти не выросла = поглощение сверху.
    absorb_up = absorb["delta"].sum() > 0 and (absorb.iloc[-1]["close"] - absorb.iloc[0]["close"]) <= 0
    absorb_down = absorb["delta"].sum() < 0 and (absorb.iloc[-1]["close"] - absorb.iloc[0]["close"]) >= 0

    # --- Итоговое решение по покупке ---
    if long_context and strong_up and close_high:
        if overbought:
            signal = "ОЖИДАНИЕ (лонг придержан)"
            reasons.append("Все условия покупки есть, но цена перекуплена")
            reasons.append(f"RSI {rsi:.0f} или цена у верхней 3-й сигмы VWAP")
            reasons.append("Вход на экстремуме рискован, ждём отката к VWAP")
        elif absorb_up:
            signal = "ОСТОРОЖНО (возможно поглощение)"
            reasons.append("Дельта на покупку сильная, но цена не растёт")
            reasons.append("Возможно поглощение крупным продавцом, риск разворота вниз")
        else:
            signal = "ПОКУПКА"
            reasons.append("Цена выше скользящей средней и выше VWAP")
            reasons.append(f"Кумулятивная дельта сессии положительная ({last['cum_delta']:.0f})")
            reasons.append(f"Дельта бара {last['delta']:.0f} при средней {avg_abs_delta:.0f}, сильное давление покупок")
            reasons.append(f"Закрытие в верхней части бара ({last['close_pos'] * 100:.0f}% диапазона)")
            reasons.append(f"RSI {rsi:.0f} в норме, экстремума по сигмам VWAP нет")

    # --- Итоговое решение по продаже ---
    elif short_context and strong_down and close_low:
        if oversold:
            signal = "ОЖИДАНИЕ (шорт придержан)"
            reasons.append("Все условия продажи есть, но цена перепродана")
            reasons.append(f"RSI {rsi:.0f} или цена у нижней 3-й сигмы VWAP")
            reasons.append("Вход на экстремуме рискован, ждём отскока к VWAP")
        elif absorb_down:
            signal = "ОСТОРОЖНО (возможно поглощение)"
            reasons.append("Дельта на продажу сильная, но цена не падает")
            reasons.append("Возможно поглощение крупным покупателем, риск разворота вверх")
        else:
            signal = "ПРОДАЖА"
            reasons.append("Цена ниже скользящей средней и ниже VWAP")
            reasons.append(f"Кумулятивная дельта сессии отрицательная ({last['cum_delta']:.0f})")
            reasons.append(f"Дельта бара {last['delta']:.0f} при средней {avg_abs_delta:.0f}, сильное давление продаж")
            reasons.append(f"Закрытие в нижней части бара ({last['close_pos'] * 100:.0f}% диапазона)")
            reasons.append(f"RSI {rsi:.0f} в норме, экстремума по сигмам VWAP нет")

    # --- Нет сигнала, поясняем чего не хватает ---
    else:
        signal = "НЕЙТРАЛЬНО"
        if not (long_context or short_context):
            reasons.append("Нет ясного контекста: цена, VWAP и дельта не согласованы")
        elif long_context and not (strong_up and close_high):
            reasons.append("Контекст бычий, но нет сильного триггера дельты на покупку")
        elif short_context and not (strong_down and close_low):
            reasons.append("Контекст медвежий, но нет сильного триггера дельты на продажу")
        else:
            reasons.append("Условия входа не совпали полностью")
        reasons.append(f"Цена {price:.0f} | VWAP {last['vwap']:.0f} | MA {last['ma']:.0f} | RSI {rsi:.0f} | кум.дельта {last['cum_delta']:.0f}")

    return {
        "signal": signal,
        "reasons": reasons,
        "price": price,
        "vwap": last["vwap"],
        "delta": last["delta"],
        "cum_delta": last["cum_delta"],
    }


# -----------------------------------------------------------------------------
# Обработка одного инструмента
# -----------------------------------------------------------------------------
def analyze_instrument(ticker: str) -> dict:
    df = load_trades(ticker)
    if df.empty:
        return {
            "ticker": ticker,
            "signal": "НЕТ СДЕЛОК",
            "reasons": ["Файл сделок пуст или не найден"],
            "price": None,
        }
    
    bars = build_bars(df)
    bars = add_indicators(bars)
    result = make_signal(bars)
    
    result["ticker"] = ticker
    result["bars_count"] = len(bars)
    return result


# -----------------------------------------------------------------------------
# Вывод в консоль
# -----------------------------------------------------------------------------
def clear_console():
    os.system("cls" if os.name == "nt" else "clear")


def print_dashboard(results: list):
    clear_console()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    print("=" * 78)
    print(f" КЛАСТЕРНЫЙ СОВЕТНИК | обновлено: {now}")
    print("=" * 78)
    
    for r in results:
        print()
        price_str = f"{r['price']:.0f}" if r["price"] is not None else "нет"
        print(f" {r['ticker']:<6} | {r['signal']:<28} | цена: {price_str}")
        
        if r.get("bars_count") is not None:
            print(f" баров сегодня: {r['bars_count']}")
            
        print(" обоснование:")
        for reason in r["reasons"]:
            print(f" - {reason}")
            
    print("-" * 78)
    print()
    print(" Инструмент только показывает подсказки. Решение и риск на вас.")
    print(" Автоторговли нет. Выход из программы: Ctrl+C")


# -----------------------------------------------------------------------------
# Главный цикл
# -----------------------------------------------------------------------------
def main():
    print("Запуск кластерного советника. Первое чтение данных...")
    try:
        while True:
            results = []
            for ticker in INSTRUMENTS:
                try:
                    res = analyze_instrument(ticker)
                except Exception as e:
                    res = {
                        "ticker": ticker,
                        "signal": "ОШИБКА",
                        "reasons": ["Сбой обработки: " + str(e)],
                        "price": None,
                    }
                results.append(res)
            print_dashboard(results)
            time.sleep(REFRESH_SECONDS)
    except KeyboardInterrupt:
        print()
        print("Советник остановлен пользователем.")
if __name__ == "__main__":
    main()