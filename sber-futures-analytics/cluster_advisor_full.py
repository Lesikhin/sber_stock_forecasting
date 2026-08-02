"""
Кластерный советник: тренд и развороты по ленте обезличенных сделок.

Инструмент только отображает подсказки. Решения и риск на пользователе.
Автоторговли нет.
"""

import glob
import json
import os
import time
from datetime import datetime

import pandas as pd


# -----------------------------------------------------------------------------
# Конфигурация
# -----------------------------------------------------------------------------
DATA_DIR = "data"
INSTRUMENTS = ["RIU6", "BRQ6", "SiU6", "SRU6"]

BAR_SECONDS = 300          # длительность бара в секундах (5 минут)
MA_PERIOD = 20             # период скользящей средней по барам
DELTA_LOOKBACK = 10        # число баров для оценки нормы дельты
DELTA_STRONG_MULT = 1.8    # во сколько раз дельта превышает норму для тренда
CLIMAX_MULT = 2.2          # превышение дельты и объёма для кульминации
CLOSE_POS_THRESHOLD = 0.66 # доля диапазона бара для закрытия в верхней части
ATR_PERIOD = 14            # период ATR
REFRESH_SECONDS = 5        # период обновления консоли

# Фильтры фазы рынка
ADX_PERIOD = 14
ADX_THRESHOLD = 25.0
EFFICIENCY_WINDOW = 15
EFFICIENCY_THRESHOLD = 0.40

# Уровни задержки (профиль объёма и скопления экстремумов)
LEVEL_BINS = 60            # на сколько корзин делим ценовой диапазон дня
LEVEL_TOP_N = 3           # сколько сильнейших уровней показываем
LEVEL_NEAR_ATR = 0.5      # близость к уровню в долях ATR для предупреждения
LEVEL_MAX_ATR = 6.0       # уровни дальше этого (в ATR) от цены не показываем

ABSORB_TOLERANCE_ATR = 0.5   # на сколько ATR подтв. бар может превысить экстремум
EXTREME_LOOKBACK = 3         # за сколько баров назад ищем касание сигмы

AVG_WINDOW = 10              # окно (в барах) для средних дельты и объёма при оценке кульминации


# -----------------------------------------------------------------------------
# Чтение тиковых данных
# -----------------------------------------------------------------------------
def load_trades(ticker):
    """Читает jsonl-файлы обезличенных сделок по тикеру за сегодня."""
    today = datetime.now().strftime("%Y-%m-%d")
    pattern = os.path.join(
        DATA_DIR, f"allTrades_{ticker}_{today}.jsonl"
    )
    files = glob.glob(pattern)
    if not files:
        return pd.DataFrame()

    rows = []
    for path in files:
        try:
            with open(path, "r", encoding="utf-8") as handle:
                for line in handle:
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

    frame = pd.DataFrame(rows)
    frame = frame.dropna(subset=["timestamp", "price", "volume", "side"])
    frame["timestamp"] = frame["timestamp"].astype("int64")
    frame["price"] = frame["price"].astype(float)
    frame["volume"] = frame["volume"].astype(float)
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    
    return frame

def log_signal(result):
    """Пишет событие смены сигнала в jsonl и в текстовый лог за сегодня."""
    today = datetime.now().strftime("%Y-%m-%d")
    now = datetime.now().strftime("%H:%M:%S")
    record = {
        "time": now,
        "date": today,
        "ticker": result.get("ticker"),
        "signal": result.get("signal"),
        "price": result.get("price"),
        "vwap": result.get("vwap"),
        "adx": result.get("adx"),
        "efficiency": result.get("efficiency"),
        "cum_delta": result.get("cum_delta"),
        "levels": result.get("levels"),
        "reasons": result.get("reasons"),
    }
    json_path = os.path.join(DATA_DIR, "signals_" + today + ".jsonl")
    text_path = os.path.join(DATA_DIR, "signals_" + today + ".txt")
    try:
        with open(json_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        pass
    if record["price"] is not None:
        price_str = "%.0f" % record["price"]
    else:
        price_str = "нет"
    try:
        with open(text_path, "a", encoding="utf-8") as handle:
            handle.write("=" * 60 + "\n")
            handle.write(
                "%s | %s | %s | цена %s\n"
                % (now, record["ticker"], record["signal"], price_str)
            )
            for reason in (record["reasons"] or []):
                handle.write("   - " + str(reason) + "\n")
    except OSError:
        pass
# -----------------------------------------------------------------------------
# Построение пятиминутных кластеров
# -----------------------------------------------------------------------------
def build_bars(frame):
    """Строит пятиминутные бары с дельтой и положением закрытия."""
    if frame.empty:
        return pd.DataFrame()

    frame = frame.copy()
    frame["bar_id"] = (frame["timestamp"] // 1000 // BAR_SECONDS) * BAR_SECONDS
    bars = []
    
    for bar_id, group in frame.groupby("bar_id"):
        buy_vol = group.loc[group["side"] == "Buy", "volume"].sum()
        sell_vol = group.loc[group["side"] == "Sell", "volume"].sum()
        total_vol = group["volume"].sum()
        open_price = float(group.iloc[0]["price"])
        close_price = float(group.iloc[-1]["price"])
        high_price = float(group["price"].max())
        low_price = float(group["price"].min())
        price_range = high_price - low_price
        
        if price_range > 0:
            close_pos = (close_price - low_price) / price_range
        else:
            close_pos = 0.5
            
        bars.append(
            {
                "bar_id": bar_id,
                "time": datetime.fromtimestamp(bar_id).strftime("%H:%M"),
                "open": open_price,
                "high": high_price,
                "low": low_price,
                "close": close_price,
                "volume": total_vol,
                "delta": buy_vol - sell_vol,
                "close_pos": close_pos,
            }
        )
        
    result = pd.DataFrame(bars).sort_values("bar_id").reset_index(drop=True)
    result["cum_delta"] = result["delta"].cumsum()
    
    return result


# -----------------------------------------------------------------------------
# Индикаторы: скользящая средняя, VWAP с тремя сигмами, ATR
# -----------------------------------------------------------------------------
def add_indicators(bars):
    """Добавляет MA, VWAP с сигмами 1, 2, 3 и ATR."""
    if bars.empty:
        return bars

    result = bars.copy()
    result["ma"] = result["close"].rolling(MA_PERIOD, min_periods=1).mean()
    typical = (result["high"] + result["low"] + result["close"]) / 3
    cum_vol = result["volume"].cumsum().replace(0, 1e-9)
    result["vwap"] = (typical * result["volume"]).cumsum() / cum_vol
    
    variance = ((typical - result["vwap"]) ** 2 * result["volume"]).cumsum()
    variance = variance / cum_vol
    sigma = variance ** 0.5
    
    result["s1u"] = result["vwap"] + sigma
    result["s1l"] = result["vwap"] - sigma
    result["s2u"] = result["vwap"] + 2 * sigma
    result["s2l"] = result["vwap"] - 2 * sigma
    result["s3u"] = result["vwap"] + 3 * sigma
    result["s3l"] = result["vwap"] - 3 * sigma
    
    true_range = (result["high"] - result["low"]).abs()
    result["atr"] = true_range.rolling(ATR_PERIOD, min_periods=1).mean()
    
    return result


# -----------------------------------------------------------------------------
# Фильтры фазы: классический ADX по Уайлдеру и эффективность хода
# -----------------------------------------------------------------------------
def add_phase_filters(bars):
    """Добавляет ADX (Уайлдер, период 14) и эффективность хода."""
    if bars.empty:
        return bars

    result = bars.copy()
    high = result["high"].values
    low = result["low"].values
    close = result["close"].values
    count = len(result)
    
    plus_dm = [0.0] * count
    minus_dm = [0.0] * count
    true_range = [0.0] * count
    
    for i in range(1, count):
        up_move = high[i] - high[i - 1]
        down_move = low[i - 1] - low[i]
        if up_move > down_move and up_move > 0:
            plus_dm[i] = up_move
        if down_move > up_move and down_move > 0:
            minus_dm[i] = down_move
        true_range[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1]),
        )

    period = ADX_PERIOD

    def wilder_smooth(values):
        out = [0.0] * count
        if count <= period:
            running = 0.0
            for i in range(count):
                running += values[i]
                out[i] = running
            return out
            
        out[period] = sum(values[1 : period + 1])
        for i in range(period + 1, count):
            out[i] = out[i - 1] - (out[i - 1] / period) + values[i]
        return out

    sm_plus = wilder_smooth(plus_dm)
    sm_minus = wilder_smooth(minus_dm)
    sm_tr = wilder_smooth(true_range)
    
    plus_di = [0.0] * count
    minus_di = [0.0] * count
    dx = [0.0] * count
    
    for i in range(count):
        if sm_tr[i] > 0:
            plus_di[i] = 100.0 * sm_plus[i] / sm_tr[i]
            minus_di[i] = 100.0 * sm_minus[i] / sm_tr[i]
        di_sum = plus_di[i] + minus_di[i]
        if di_sum > 0:
            dx[i] = 100.0 * abs(plus_di[i] - minus_di[i]) / di_sum

    adx = [0.0] * count
    start = 2 * period
    if count > start:
        adx[start] = sum(dx[period + 1 : start + 1]) / period
        for i in range(start + 1, count):
            adx[i] = (adx[i - 1] * (period - 1) + dx[i]) / period

    result["adx"] = adx
    result["plus_di"] = plus_di
    result["minus_di"] = minus_di

    efficiency = []
    closes = result["close"].values
    for i in range(count):
        window_start = max(0, i - EFFICIENCY_WINDOW + 1)
        window = closes[window_start : i + 1]
        if len(window) < 2:
            efficiency.append(0.0)
            continue
        net = abs(window[-1] - window[0])
        path = sum(
            abs(window[k] - window[k - 1]) for k in range(1, len(window))
        )
        efficiency.append(net / path if path > 0 else 0.0)

    result["efficiency"] = efficiency
    result["trend_phase"] = (
        (result["adx"] >= ADX_THRESHOLD)
        & (result["efficiency"] >= EFFICIENCY_THRESHOLD)
    )
    
    return result
def find_levels(frame, bars):
    """Находит горизонтальные уровни задержки за день.
    Использует профиль объёма (объём по ценовым корзинам)
    и скопления экстремумов (максимумы и минимумы баров).
    Возвращает список цен-уровней, отсортированный по силе.
    """
    if frame.empty or bars.empty:
        return []
    prices = frame["price"].values
    volumes = frame["volume"].values
    low = float(prices.min())
    high = float(prices.max())
    span = high - low
    if span <= 0:
        return []
    bin_width = span / LEVEL_BINS
    if bin_width <= 0:
        return []
    # --- Профиль объёма: сумма объёма по корзинам ---
    vol_profile = {}
    for price, vol in zip(prices, volumes):
        idx = int((price - low) / bin_width)
        if idx >= LEVEL_BINS:
            idx = LEVEL_BINS - 1
        vol_profile[idx] = vol_profile.get(idx, 0.0) + vol
    # --- Скопления экстремумов: считаем касания максимумов и минимумов ---
    touch_profile = {}
    for _, bar in bars.iterrows():
        for extremum in (bar["high"], bar["low"]):
            idx = int((extremum - low) / bin_width)
            if idx < 0:
                idx = 0
            if idx >= LEVEL_BINS:
                idx = LEVEL_BINS - 1
            touch_profile[idx] = touch_profile.get(idx, 0.0) + 1.0
    # --- Нормируем обе метрики к диапазону 0..1 и складываем ---
    max_vol = max(vol_profile.values()) if vol_profile else 1.0
    max_touch = max(touch_profile.values()) if touch_profile else 1.0
    score = {}
    for idx in range(LEVEL_BINS):
        v = vol_profile.get(idx, 0.0) / max_vol
        t = touch_profile.get(idx, 0.0) / max_touch
        score[idx] = v + t
    # --- Отбираем сильнейшие корзины, объединяя соседние ---
    ranked = sorted(score.items(), key=lambda kv: kv[1], reverse=True)
    chosen = []
    used = set()
    for idx, value in ranked:
        if value <= 0:
            continue
        # пропускаем корзину, если рядом уже выбран уровень
        if any(abs(idx - u) <= 1 for u in used):
            continue
        level_price = low + (idx + 0.5) * bin_width
        chosen.append((level_price, value))
        used.add(idx)
        if len(chosen) >= LEVEL_TOP_N * 2:
            break
    chosen.sort(key=lambda x: x[1], reverse=True)
    return [round(p, 1) for p, _ in chosen[:LEVEL_TOP_N]]

def bar_imbalance(frame, bar_id, ratio=3.0, bins=20):
    """Упрощённый кластерный имбаланс внутри одного бара.
    Раскладывает сделки бара по ценовым корзинам, считает покупки
    и продажи на каждой, ищет диагональные перекосы.
    Возвращает словарь со сводкой имбаланса (только для справки).
    """
    part = frame[
        (frame["timestamp"] // 1000 // BAR_SECONDS) * BAR_SECONDS == bar_id
    ]
    if part.empty:
        return {"text": "имбаланс: нет данных бара", "bull": 0, "bear": 0}
    prices = part["price"].values
    low = float(prices.min())
    high = float(prices.max())
    span = high - low
    if span <= 0:
        return {"text": "имбаланс: бар без диапазона", "bull": 0, "bear": 0}
    bin_width = span / bins
    if bin_width <= 0:
        return {"text": "имбаланс: нет диапазона", "bull": 0, "bear": 0}
    # Объём покупок и продаж по корзинам.
    buy = {}
    sell = {}
    for _, trade in part.iterrows():
        idx = int((trade["price"] - low) / bin_width)
        if idx >= bins:
            idx = bins - 1
        if trade["side"] == "Buy":
            buy[idx] = buy.get(idx, 0.0) + trade["volume"]
        else:
            sell[idx] = sell.get(idx, 0.0) + trade["volume"]
    bull_count = 0  # бычьи имбалансы (покупки продавили низ)
    bear_count = 0  # медвежьи имбалансы (продажи продавили верх)
    # Бычий: покупки на уровне против продаж на уровень ниже.
    for idx in range(1, bins):
        b = buy.get(idx, 0.0)
        s_below = sell.get(idx - 1, 0.0)
        if s_below > 0 and b >= s_below * ratio:
            bull_count += 1
    # Медвежий: продажи на уровне против покупок на уровень выше.
    for idx in range(bins - 1):
        s = sell.get(idx, 0.0)
        b_above = buy.get(idx + 1, 0.0)
        if b_above > 0 and s >= b_above * ratio:
            bear_count += 1
    if bull_count > bear_count:
        verdict = "перекос вверх (агрессивные покупки продавливают)"
    elif bear_count > bull_count:
        verdict = "перекос вниз (агрессивные продажи продавливают)"
    else:
        verdict = "имбаланс сбалансирован (нет ясного перекоса)"
    text = ("Имбаланс бара: бычьих %d, медвежьих %d — %s"
            % (bull_count, bear_count, verdict))
    return {"text": text, "bull": bull_count, "bear": bear_count}

def zone_label(row):
    """Возвращает словесное описание зоны цены относительно сигм."""
    price = row["close"]
    vwap = row["vwap"]
    if price >= row["s3u"]:
        return "за 3-й сигмой сверху (экстремум перекупленности)"
    if price >= row["s2u"]:
        return "между 2-й и 3-й сигмой сверху"
    if price >= row["s1u"]:
        return "между 1-й и 2-й сигмой сверху"
    if price >= vwap:
        return "между VWAP и 1-й сигмой сверху"
    if price >= row["s1l"]:
        return "между VWAP и 1-й сигмой снизу"
    if price >= row["s2l"]:
        return "между 1-й и 2-й сигмой снизу"
    if price >= row["s3l"]:
        return "между 2-й и 3-й сигмой снизу"
    return "за 3-й сигмой снизу (экстремум перепроданности)"

def levels_info(price, atr, levels):
    """Формирует строки о ближайших уровнях задержки и предупреждение.
    Возвращает кортеж: список строк для вывода и флаг близости к уровню.
    """
    lines = []
    near_flag = False
    if not levels or atr <= 0:
        return lines, near_flag
    # Отсекаем уровни, слишком далёкие от текущей цены.
    close_levels = [lv for lv in levels if abs(lv - price) <= LEVEL_MAX_ATR * atr]
    if not close_levels:
        return lines, near_flag
    above = sorted([lv for lv in close_levels if lv > price])
    below = sorted([lv for lv in close_levels if lv <= price], reverse=True)
    if above:
        dist = above[0] - price
        mark = " <== рядом!" if dist <= LEVEL_NEAR_ATR * atr else ""
        lines.append("Уровень сверху: %.1f (%.0f пт)%s" % (above[0], dist, mark))
        if dist <= LEVEL_NEAR_ATR * atr:
            near_flag = True
    if below:
        dist = price - below[0]
        mark = " <== рядом!" if dist <= LEVEL_NEAR_ATR * atr else ""
        lines.append("Уровень снизу: %.1f (%.0f пт)%s" % (below[0], dist, mark))
        if dist <= LEVEL_NEAR_ATR * atr:
            near_flag = True
    return lines, near_flag

# -----------------------------------------------------------------------------
# Упаковка результата
# -----------------------------------------------------------------------------
def pack_result(signal, reasons, row, levels):
    """Собирает результат, добавляя зону по сигмам и уровни задержки."""
    price = row["close"]
    atr = row["atr"] if row["atr"] > 0 else 1.0
    reasons = list(reasons)
    reasons.append("Зона цены: " + zone_label(row))
    level_lines, near = levels_info(price, atr, levels)
    for line in level_lines:
        reasons.append(line)
    if near and signal not in ("НЕЙТРАЛЬНО", "НЕТ ДАННЫХ"):
        reasons.append(
            "ВНИМАНИЕ: цена у уровня задержки, вход рискован, "
            "здесь возможно застревание"
        )
    return {
        "signal": signal,
        "reasons": reasons,
        "price": price,
        "vwap": row["vwap"],
        "delta": row["delta"],
        "cum_delta": row["cum_delta"],
        "adx": row["adx"],
        "efficiency": row["efficiency"],
    }
def explain_no_signal(confirm, climax, avg_abs_delta, avg_vol):
    """Разбирает, чего не хватило до сигнала, и возвращает пояснения."""
    lines = []
    price = confirm["close"]
    below_s2 = climax["close"] <= climax["s2l"]
    above_s2 = climax["close"] >= climax["s2u"]
    in_trend_zone = confirm["s2l"] <= price <= confirm["s2u"]
    # --- Разбор трендовой ситуации ---
    if in_trend_zone:
        if not confirm["trend_phase"]:
            adx_ok = confirm["adx"] >= ADX_THRESHOLD
            eff_ok = confirm["efficiency"] >= EFFICIENCY_THRESHOLD
            adx_txt = "ADX %.0f (%s порог %.0f)" % (
                confirm["adx"],
                "выше" if adx_ok else "ниже",
                ADX_THRESHOLD,
            )
            eff_txt = "эфф. %.2f (%s порог %.2f)" % (
                confirm["efficiency"],
                "выше" if eff_ok else "ниже",
                EFFICIENCY_THRESHOLD,
            )
            if adx_ok and not eff_ok:
                cause = "движение неэффективное (пила), хотя ADX высокий"
            elif eff_ok and not adx_ok:
                cause = "нет силы направленного движения по ADX"
            else:
                cause = "оба фильтра ниже порога"
            lines.append(
                "Тренд: фаза боковая. " + adx_txt + " | " + eff_txt
                + ". Причина: " + cause + ". Трендовые входы заблокированы"
            )
        else:
            above_ma = price > confirm["ma"]
            above_vwap = price > confirm["vwap"]
            strong_up = (confirm["delta"] > 0
                         and abs(confirm["delta"]) > avg_abs_delta * DELTA_STRONG_MULT)
            strong_down = (confirm["delta"] < 0
                           and abs(confirm["delta"]) > avg_abs_delta * DELTA_STRONG_MULT)
            close_high = confirm["close_pos"] >= CLOSE_POS_THRESHOLD
            close_low = confirm["close_pos"] <= 1 - CLOSE_POS_THRESHOLD
            # Определяем, к какой стороне рынок ближе
            if above_ma and above_vwap:
                lines.append(
                    "Тренд вверх: фон бычий (цена выше MA и VWAP), фаза трендовая. "
                    "Не хватает для покупки:"
                )
                missing = []
                if confirm["cum_delta"] <= 0:
                    missing.append(
                        "кум.дельта не положительная (%.0f)" % confirm["cum_delta"]
                    )
                if not strong_up:
                    missing.append(
                        "дельта бара слабая (%.0f при пороге %.0f)"
                        % (confirm["delta"], avg_abs_delta * DELTA_STRONG_MULT)
                    )
                if not close_high:
                    missing.append(
                        "закрытие не в верхней части бара (%.0f%%)"
                        % (confirm["close_pos"] * 100)
                    )
                lines.append("  " + ("; ".join(missing) if missing else "всё есть"))
            elif not above_ma and not above_vwap:
                lines.append(
                    "Тренд вниз: фон медвежий (цена ниже MA и VWAP), фаза трендовая. "
                    "Не хватает для продажи:"
                )
                missing = []
                if confirm["cum_delta"] >= 0:
                    missing.append(
                        "кум.дельта не отрицательная (%.0f)" % confirm["cum_delta"]
                    )
                if not strong_down:
                    missing.append(
                        "дельта бара слабая (%.0f при пороге -%.0f)"
                        % (confirm["delta"], avg_abs_delta * DELTA_STRONG_MULT)
                    )
                if not close_low:
                    missing.append(
                        "закрытие не в нижней части бара (%.0f%%)"
                        % (confirm["close_pos"] * 100)
                    )
                lines.append("  " + ("; ".join(missing) if missing else "всё есть"))
            else:
                lines.append(
                    "Тренд: фаза трендовая, но цена и MA/VWAP не согласованы "
                    "(нет ясной стороны)"
                )
    else:
        lines.append(
            "Тренд: цена вне трендовой зоны (за 2-й сигмой), "
            "здесь работают только развороты"
        )
    # --- Разбор разворотной ситуации ---
    if below_s2 or above_s2:
        side = "вверх (у нижних сигм)" if below_s2 else "вниз (у верхних сигм)"
        lines.append("Разворот " + side + ". Проверка условий:")
        if below_s2:
            is_climax = (climax["delta"] < 0
                         and abs(climax["delta"]) > avg_abs_delta * CLIMAX_MULT
                         and climax["volume"] > avg_vol * 1.5)
            absorbed = confirm["low"] >= climax["low"]
            turn = confirm["delta"] > 0 and confirm["close_pos"] >= 0.5
        else:
            is_climax = (climax["delta"] > 0
                         and abs(climax["delta"]) > avg_abs_delta * CLIMAX_MULT
                         and climax["volume"] > avg_vol * 1.5)
            absorbed = confirm["high"] <= climax["high"]
            turn = confirm["delta"] < 0 and confirm["close_pos"] <= 0.5
        lines.append(
            "  кульминация: %s | поглощение: %s | смена дельты: %s"
            % ("да" if is_climax else "нет",
               "да" if absorbed else "нет",
               "да" if turn else "нет")
        )
        if not is_climax:
            lines.append(
                "  нет кульминации: дельта %.0f при пороге %.0f, объём %.0f при норме %.0f"
                % (climax["delta"], avg_abs_delta * CLIMAX_MULT,
                   climax["volume"], avg_vol)
            )
    else:
        lines.append(
            "Разворот: цена не у 2-й/3-й сигмы, экстремума нет, разворот не рассматривается"
        )
    return lines    
def make_signal(bars, levels):
    """Формирует торговую рекомендацию по последнему закрытому бару.
    Логика: сначала пробуем развороты у сигм (с расширенной зоной и
    смягчённым поглощением), затем трендовые входы, иначе нейтрально
    с развёрнутой диагностикой.
    """
    if len(bars) < AVG_WINDOW + EXTREME_LOOKBACK + 5:
        return {
            "ticker": None,
            "signal": "НЕТ ДАННЫХ",
            "reasons": ["Недостаточно баров для анализа"],
            "price": None,
        }
    # confirm — подтверждающий (последний закрытый) бар,
    # climax — кульминационный (предыдущий) бар.
    confirm = bars.iloc[-2]
    climax = bars.iloc[-3]
    price = float(confirm["close"])
    # Средние для оценки аномальности дельты и объёма.
    window = bars.iloc[-(AVG_WINDOW + 2):-2]
    avg_abs_delta = window["delta"].abs().mean() if len(window) else 1.0
    avg_vol = window["volume"].mean() if len(window) else 1.0
    if avg_abs_delta <= 0:
        avg_abs_delta = 1.0
    if avg_vol <= 0:
        avg_vol = 1.0
    atr_now = float(confirm["atr"]) if confirm["atr"] > 0 else 1.0
    reasons = []
    # --- Касание сигмы за последние EXTREME_LOOKBACK баров (расширенная зона) ---
    lookback = bars.iloc[-(EXTREME_LOOKBACK + 3):-2]
    touched_lower = bool((lookback["close"] <= lookback["s2l"]).any()) \
        or bool(climax["close"] <= climax["s2l"])
    touched_upper = bool((lookback["close"] >= lookback["s2u"]).any()) \
        or bool(climax["close"] >= climax["s2u"])
    below_s2 = touched_lower
    below_s3 = bool(climax["close"] <= climax["s3l"])
    above_s2 = touched_upper
    above_s3 = bool(climax["close"] >= climax["s3u"])
    in_trend_zone = confirm["s2l"] <= price <= confirm["s2u"]
    # --- Разворот вверх (у нижних сигм) ---
    if below_s2:
        is_climax = (
            climax["delta"] < 0
            and abs(climax["delta"]) > avg_abs_delta * CLIMAX_MULT
            and climax["volume"] > avg_vol * 1.5
        )
        absorbed = confirm["low"] >= climax["low"] - ABSORB_TOLERANCE_ATR * atr_now
        turn = confirm["delta"] > 0 and confirm["close_pos"] >= 0.5
        if is_climax and absorbed and turn:
            zone = "3-й сигмы" if below_s3 else "2-й сигмы"
            reasons.append(
                "Цена достигла нижней %s VWAP (экстремум, зона +%d бара)"
                % (zone, EXTREME_LOOKBACK)
            )
            reasons.append(
                "Кульминация продаж: дельта %.0f при норме %.0f"
                % (climax["delta"], avg_abs_delta)
            )
            reasons.append("Продажи поглощены (с допуском): минимум удержан")
            reasons.append(
                "Инициатива у покупателей: дельта +%.0f, закрытие вверху бара"
                % confirm["delta"]
            )
            reasons.append("Ожидаемый ход: возврат к VWAP %.0f" % confirm["vwap"])
            return pack_result("РАЗВОРОТ ВВЕРХ (лонг)", reasons, confirm, levels)
    # --- Разворот вниз (у верхних сигм) ---
    if above_s2:
        is_climax = (
            climax["delta"] > 0
            and abs(climax["delta"]) > avg_abs_delta * CLIMAX_MULT
            and climax["volume"] > avg_vol * 1.5
        )
        absorbed = confirm["high"] <= climax["high"] + ABSORB_TOLERANCE_ATR * atr_now
        turn = confirm["delta"] < 0 and confirm["close_pos"] <= 0.5
        if is_climax and absorbed and turn:
            zone = "3-й сигмы" if above_s3 else "2-й сигмы"
            reasons.append(
                "Цена достигла верхней %s VWAP (экстремум, зона +%d бара)"
                % (zone, EXTREME_LOOKBACK)
            )
            reasons.append(
                "Кульминация покупок: дельта +%.0f при норме %.0f"
                % (climax["delta"], avg_abs_delta)
            )
            reasons.append("Покупки поглощены (с допуском): максимум удержан")
            reasons.append(
                "Инициатива у продавцов: дельта %.0f, закрытие внизу бара"
                % confirm["delta"]
            )
            reasons.append("Ожидаемый ход: возврат к VWAP %.0f" % confirm["vwap"])
            return pack_result("РАЗВОРОТ ВНИЗ (шорт)", reasons, confirm, levels)
    # --- Трендовые входы (только в трендовой фазе и внутри 2-й сигмы) ---
    if confirm["trend_phase"] and in_trend_zone:
        above_ma = price > confirm["ma"]
        above_vwap = price > confirm["vwap"]
        strong_up = (
            confirm["delta"] > 0
            and abs(confirm["delta"]) > avg_abs_delta * DELTA_STRONG_MULT
        )
        strong_down = (
            confirm["delta"] < 0
            and abs(confirm["delta"]) > avg_abs_delta * DELTA_STRONG_MULT
        )
        close_high = confirm["close_pos"] >= CLOSE_POS_THRESHOLD
        close_low = confirm["close_pos"] <= 1 - CLOSE_POS_THRESHOLD
        # Тренд вверх: покупка.
        if above_ma and above_vwap and confirm["cum_delta"] > 0 \
                and strong_up and close_high:
            reasons.append("Фаза рынка: тренд (ADX %.0f, эфф. %.2f)"
                           % (confirm["adx"], confirm["efficiency"]))
            reasons.append("Фон бычий: цена выше MA %.0f и VWAP %.0f"
                           % (confirm["ma"], confirm["vwap"]))
            reasons.append("Кум.дельта положительная: %.0f" % confirm["cum_delta"])
            reasons.append("Сильная дельта бара: +%.0f, закрытие вверху"
                           % confirm["delta"])
            return pack_result("ТРЕНД: ПОКУПКА", reasons, confirm, levels)
        # Тренд вниз: продажа.
        if not above_ma and not above_vwap and confirm["cum_delta"] < 0 \
                and strong_down and close_low:
            reasons.append("Фаза рынка: тренд (ADX %.0f, эфф. %.2f)"
                           % (confirm["adx"], confirm["efficiency"]))
            reasons.append("Фон медвежий: цена ниже MA %.0f и VWAP %.0f"
                           % (confirm["ma"], confirm["vwap"]))
            reasons.append("Кум.дельта отрицательная: %.0f" % confirm["cum_delta"])
            reasons.append("Сильная дельта бара: %.0f, закрытие внизу"
                           % confirm["delta"])
            return pack_result("ТРЕНД: ПРОДАЖА", reasons, confirm, levels)
    # --- Нет сигнала: диагностика и разбор, чего не хватило ---
    phase = "тренд" if confirm["trend_phase"] else "боковик"
    reasons.append("Сетапа нет. Фаза рынка: " + phase)
    reasons.append(
        "Цена %.0f | VWAP %.0f | ADX %.0f | эфф. %.2f | кум.дельта %.0f"
        % (price, confirm["vwap"], confirm["adx"],
           confirm["efficiency"], confirm["cum_delta"])
    )
    reasons.append(
        "Сигмы: s1 %.0f/%.0f | s2 %.0f/%.0f | s3 %.0f/%.0f"
        % (confirm["s1l"], confirm["s1u"],
           confirm["s2l"], confirm["s2u"],
           confirm["s3l"], confirm["s3u"])
    )
    for line in explain_no_signal(confirm, climax, avg_abs_delta, avg_vol):
        reasons.append(line)
    return pack_result("НЕЙТРАЛЬНО", reasons, confirm, levels)


# ---------------------------------------------------------------------------
# Обработка одного инструмента
# ---------------------------------------------------------------------------
def analyze_instrument(ticker):
    """Полный разбор инструмента с уровнями и справочным имбалансом."""
    frame = load_trades(ticker)
    if frame.empty:
        return {
            "ticker": ticker,
            "signal": "НЕТ СДЕЛОК",
            "reasons": ["Файл сделок пуст или не найден"],
            "price": None,
        }
    bars = build_bars(frame)
    bars = add_indicators(bars)
    bars = add_phase_filters(bars)
    levels = find_levels(frame, bars)
    result = make_signal(bars, levels)
    # Справочный имбаланс по последнему закрытому бару.
    if len(bars) >= 2:
        confirm_bar_id = bars.iloc[-2]["bar_id"]
        imb = bar_imbalance(frame, confirm_bar_id)
        result["reasons"].append(imb["text"])
    result["ticker"] = ticker
    result["bars_count"] = len(bars)
    result["levels"] = levels
    return result
# ---------------------------------------------------------------------------
# Вывод в консоль
# ---------------------------------------------------------------------------
def clear_console():
    """Очищает консоль на Windows и Unix."""
    os.system("cls" if os.name == "nt" else "clear")
def print_dashboard(results):
    """Печатает панель рекомендаций по всем инструментам."""
    clear_console()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print("=" * 78)
    print(" КЛАСТЕРНЫЙ СОВЕТНИК (тренд + развороты) | обновлено:", now)
    print("=" * 78)
    for item in results:
        print()
        if item.get("price") is not None:
            price_str = "%.0f" % item["price"]
        else:
            price_str = "нет"
        print(
            " {:<6} | {:<24} | цена: {}".format(
                item["ticker"], item["signal"], price_str
            )
        )
        if item.get("bars_count") is not None:
            print(" баров сегодня:", item["bars_count"])
        print(" обоснование:")
        for reason in item["reasons"]:
            print("   - " + reason)
        print("-" * 78)
    print()
    print(" Инструмент только показывает подсказки. Решение и риск на вас.")
    print(" Автоторговли нет. Выход: Ctrl+C")
# ---------------------------------------------------------------------------
# Главный цикл
# ---------------------------------------------------------------------------
def main():
    """Бесконечный цикл обновления рекомендаций с логированием смен сигнала."""
    print("Запуск кластерного советника. Первое чтение данных...")
    last_signals = {}  # память последнего сигнала по каждому инструменту
    try:
        while True:
            results = []
            for ticker in INSTRUMENTS:
                try:
                    result = analyze_instrument(ticker)
                except Exception as error:  # noqa: BLE001
                    result = {
                        "ticker": ticker,
                        "signal": "ОШИБКА",
                        "reasons": ["Сбой обработки: " + str(error)],
                        "price": None,
                    }
                results.append(result)
                # Логируем только при изменении сигнала по инструменту.
                prev = last_signals.get(ticker)
                current = result.get("signal")
                if current != prev and current not in (None, "НЕТ ДАННЫХ"):
                    log_signal(result)
                    last_signals[ticker] = current
            print_dashboard(results)
            time.sleep(REFRESH_SECONDS)
    except KeyboardInterrupt:
        print()
        print("Советник остановлен пользователем.")
if __name__ == "__main__":
    main()        