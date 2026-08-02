import os
import json
import glob
from datetime import datetime

import pandas as pd

# -----------------------------------------------------------------------------
# Конфигурация
# -----------------------------------------------------------------------------
DATA_DIR = "data"
TICKER = "SRU6"

BAR_SECONDS = 300
MA_PERIOD = 20
DELTA_LOOKBACK = 10
DELTA_STRONG_MULT = 1.8  # сила дельты для трендового триггера
CLIMAX_MULT = 2.2        # во сколько раз объём/дельта превышает норму для кульминации
CLOSE_POS_THRESHOLD = 0.66
ATR_PERIOD = 14

STOP_ATR_MULT = 0.25     # зазор стопа за экстремумом кульминации в долях ATR
TREND_TARGET_ATR = 1.5   # цель по ATR для трендового хвоста и трендовых сделок
TREND_STOP_ATR = 1.0     # стоп для чистых трендовых входов

# Фильтры фазы рынка
ADX_PERIOD = 14            # период индекса силы тренда
ADX_THRESHOLD = 25.0       # выше этого значения считаем фазу трендовой
EFFICIENCY_WINDOW = 15     # окно для расчёта эффективности хода (в барах)
EFFICIENCY_THRESHOLD = 0.40  # выше этого значения считаем фазу трендовой


# -----------------------------------------------------------------------------
# Чтение тиков и построение баров
# -----------------------------------------------------------------------------
def load_all_trades(ticker: str) -> pd.DataFrame:
    pattern = os.path.join(DATA_DIR, f"allTrades_{ticker}_*.jsonl")
    files = sorted(glob.glob(pattern))
    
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
    df["day"] = df["timestamp"].apply(
        lambda ts: datetime.fromtimestamp(ts / 1000).strftime("%Y-%m-%d")
    )
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def build_bars(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
        
    df = df.copy()
    df["bar_id"] = (df["timestamp"] // 1000 // BAR_SECONDS) * BAR_SECONDS
    
    bars = []
    for bar_id, g in df.groupby("bar_id"):
        buy_vol = g.loc[g["side"] == "Buy", "volume"].sum()
        sell_vol = g.loc[g["side"] == "Sell", "volume"].sum()
        total_vol = g["volume"].sum()
        
        o = float(g.iloc[0]["price"])
        c = float(g.iloc[-1]["price"])
        h = float(g["price"].max())
        low = float(g["price"].min())
        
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
            "delta": buy_vol - sell_vol,
            "close_pos": close_pos,
        })
        
    b = pd.DataFrame(bars).sort_values("bar_id").reset_index(drop=True)
    b["cum_delta"] = b["delta"].cumsum()
    return b


def add_indicators(bars: pd.DataFrame) -> pd.DataFrame:
    if bars.empty:
        return bars
        
    b = bars.copy()
    b["ma"] = b["close"].rolling(MA_PERIOD, min_periods=1).mean()

    typical = (b["high"] + b["low"] + b["close"]) / 3
    cum_vol = b["volume"].cumsum().replace(0, 1e-9)
    b["vwap"] = (typical * b["volume"]).cumsum() / cum_vol
    
    var = ((typical - b["vwap"]) ** 2 * b["volume"]).cumsum() / cum_vol
    sigma = var ** 0.5
    
    b["s1u"] = b["vwap"] + sigma
    b["s1l"] = b["vwap"] - sigma
    b["s2u"] = b["vwap"] + 2 * sigma
    b["s2l"] = b["vwap"] - 2 * sigma
    b["s3u"] = b["vwap"] + 3 * sigma
    b["s3l"] = b["vwap"] - 3 * sigma
    
    tr = (b["high"] - b["low"]).abs()
    b["atr"] = tr.rolling(ATR_PERIOD, min_periods=1).mean()
    
    return b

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

# -----------------------------------------------------------------------------
# Симуляция одной сделки по будущим барам (честно, по закрытым барам)
# -----------------------------------------------------------------------------
def simulate_reversal(bars: pd.DataFrame, i: int, direction: int, entry: float, stop: float, atr: float, vwap_series) -> tuple:
    """
    Разворотная сделка с частичными фиксациями и возможным переходом в тренд.
    direction: 1 это вверх (лонг), -1 это вниз (шорт).
    Возвращает результат в пунктах на 1 контракт (усреднённо по долям) и метки.
    """
    part = 1.0 / 3.0
    filled = 0.0
    pnl = 0.0
    become_trend = False
    exit_reason = "end_of_day"
    
    # Целевые уровни возврата к VWAP определяем по последнему бару входа.
    row = bars.iloc[i]
    if direction == 1:
        # вход снизу, цели по возврату вверх: сигмы ближе к vwap, затем vwap
        targets = [row["s1l"], row["vwap"]]
    else:
        targets = [row["s1u"], row["vwap"]]
        
    target_idx = 0
    
    for j in range(i + 1, len(bars)):
        bar = bars.iloc[j]
        hi = bar["high"]
        lo = bar["low"]
        
        # Проверка стопа (консервативно приоритет стопу).
        if direction == 1 and lo <= stop:
            pnl += (1.0 - filled) * (stop - entry)
            exit_reason = "stop"
            filled = 1.0
            break
        if direction == -1 and hi >= stop:
            pnl += (1.0 - filled) * (entry - stop)
            exit_reason = "stop"
            filled = 1.0
            break
            
        # Частичные фиксации на ступенях возврата к VWAP.
        while target_idx < len(targets) and filled < 1.0 - part / 2:
            tgt = targets[target_idx]
            hit = (direction == 1 and hi >= tgt) or (direction == -1 and lo <= tgt)
            if not hit:
                break
            pnl += part * (tgt - entry) * direction
            filled += part
            target_idx += 1
            
        # Проверка перехода в тренд: закрытие за VWAP с дельтой в сторону сделки.
        crossed = (
            (direction == 1 and bar["close"] > bar["vwap"] and bar["delta"] > 0) or
            (direction == -1 and bar["close"] < bar["vwap"] and bar["delta"] < 0)
        )
        
        if filled >= 2 * part - 1e-9 and crossed and not become_trend:
            become_trend = True
            
        # Если перешли в тренд, последний остаток ведём до цели по ATR.
        if become_trend:
            trend_target = entry + direction * TREND_TARGET_ATR * atr
            hit_t = (direction == 1 and hi >= trend_target) or (direction == -1 and lo <= trend_target)
            if hit_t:
                pnl += (1.0 - filled) * (trend_target - entry) * direction
                exit_reason = "trend_target"
                filled = 1.0
                break
                
    # Если день кончился, закрываем остаток по последнему close.
    if filled < 1.0:
        last_close = bars.iloc[-1]["close"]
        pnl += (1.0 - filled) * (last_close - entry) * direction
        
    subtype = "reversal_to_trend" if become_trend else "reversal"
    return pnl, subtype, exit_reason


def simulate_trend(bars: pd.DataFrame, i: int, direction: int, entry: float, atr: float) -> tuple:
    """Чистая трендовая сделка: стоп и цель по ATR."""
    stop = entry - direction * TREND_STOP_ATR * atr
    target = entry + direction * TREND_TARGET_ATR * atr
    
    for j in range(i + 1, len(bars)):
        bar = bars.iloc[j]
        hi = bar["high"]
        lo = bar["low"]
        
        # Приоритет стопу при неоднозначности.
        if direction == 1 and lo <= stop:
            return (stop - entry), "stop"
        if direction == -1 and hi >= stop:
            return (entry - stop), "stop"
        if direction == 1 and hi >= target:
            return (target - entry), "target"
        if direction == -1 and lo <= target:
            return (entry - target), "target"
            
    last_close = bars.iloc[-1]["close"]
    return (last_close - entry) * direction, "end_of_day"


# -----------------------------------------------------------------------------
# Поиск сигналов и прогон одного дня
# -----------------------------------------------------------------------------
def run_day(bars: pd.DataFrame) -> list:
    trades = []
    n = len(bars)
    if n < DELTA_LOOKBACK + 3:
        return trades

    for i in range(DELTA_LOOKBACK + 1, n - 1):
        row = bars.iloc[i]
        recent = bars.iloc[i - DELTA_LOOKBACK:i]
        avg_abs_delta = recent["delta"].abs().mean()
        avg_vol = recent["volume"].mean()
        price = row["close"]
        atr = row["atr"] if row["atr"] > 0 else 1.0
        entry = bars.iloc[i + 1]["open"]  # честный вход по следующему бару
        
        # ----- Зоны -----
        in_trend_zone = row["s2l"] <= price <= row["s2u"]
        below_s2 = price <= row["s2l"]
        below_s3 = price <= row["s3l"]
        above_s2 = price >= row["s2u"]
        above_s3 = price >= row["s3u"]
        
        # ===== РАЗВОРОТ ВВЕРХ (цена внизу, за 2-й сигмой) =====
        if below_s2:
            climax = (
                row["delta"] < 0
                and abs(row["delta"]) > avg_abs_delta * CLIMAX_MULT
                and row["volume"] > avg_vol * 1.5
            )
            nxt = bars.iloc[i + 1] if i + 1 < n else None
            absorbed = nxt is not None and nxt["low"] >= row["low"]
            turn = nxt is not None and nxt["delta"] > 0 and nxt["close_pos"] >= 0.5
            
            if climax and absorbed and turn:
                stop = row["low"] - STOP_ATR_MULT * atr
                pnl, subtype, reason = simulate_reversal(bars, i + 1, 1, entry, stop, atr, None)
                strength = "s3" if below_s3 else "s2"
                trades.append({
                    "type": "reversal", "sub": subtype, "strength": strength,
                    "dir": "long", "time": row["time"], "entry": entry,
                    "pnl": pnl, "exit": reason
                })
                continue
                
        # ===== РАЗВОРОТ ВНИЗ (цена вверху, за 2-й сигмой) =====
        if above_s2:
            climax = (
                row["delta"] > 0
                and abs(row["delta"]) > avg_abs_delta * CLIMAX_MULT
                and row["volume"] > avg_vol * 1.5
            )
            nxt = bars.iloc[i + 1] if i + 1 < n else None
            absorbed = nxt is not None and nxt["high"] <= row["high"]
            turn = nxt is not None and nxt["delta"] < 0 and nxt["close_pos"] <= 0.5
            
            if climax and absorbed and turn:
                stop = row["high"] + STOP_ATR_MULT * atr
                pnl, subtype, reason = simulate_reversal(bars, i + 1, -1, entry, stop, atr, None)
                strength = "s3" if above_s3 else "s2"
                trades.append({
                    "type": "reversal", "sub": subtype, "strength": strength,
                    "dir": "short", "time": row["time"], "entry": entry,
                    "pnl": pnl, "exit": reason
                })
                continue
                
        # ===== ТРЕНД (только внутри 2-й сигмы) =====
        if in_trend_zone and row["trend_phase"]:
            above_ma = price > row["ma"]
            above_vwap = price > row["vwap"]
            strong_up = row["delta"] > 0 and abs(row["delta"]) > avg_abs_delta * DELTA_STRONG_MULT
            strong_down = row["delta"] < 0 and abs(row["delta"]) > avg_abs_delta * DELTA_STRONG_MULT
            close_high = row["close_pos"] >= CLOSE_POS_THRESHOLD
            close_low = row["close_pos"] <= 1 - CLOSE_POS_THRESHOLD
            
            if above_ma and above_vwap and row["cum_delta"] > 0 and strong_up and close_high:
                pnl, reason = simulate_trend(bars, i + 1, 1, entry, atr)
                trades.append({
                    "type": "trend", "sub": "trend", "strength": "-",
                    "dir": "long", "time": row["time"], "entry": entry,
                    "pnl": pnl, "exit": reason
                })
            elif (not above_ma) and (not above_vwap) and row["cum_delta"] < 0 and strong_down and close_low:
                pnl, reason = simulate_trend(bars, i + 1, -1, entry, atr)
                trades.append({
                    "type": "trend", "sub": "trend", "strength": "-",
                    "dir": "short", "time": row["time"], "entry": entry,
                    "pnl": pnl, "exit": reason
                })
                
    return trades


# -----------------------------------------------------------------------------
# Статистика
# -----------------------------------------------------------------------------
def print_stats(name: str, trades: list) -> None:
    if not trades:
        print(f" {name}: сделок нет")
        return
        
    total = len(trades)
    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    total_pnl = sum(t["pnl"] for t in trades)
    win_rate = len(wins) / total * 100
    avg_win = sum(t["pnl"] for t in wins) / len(wins) if wins else 0.0
    avg_loss = sum(t["pnl"] for t in losses) / len(losses) if losses else 0.0
    
    print(f" {name}:")
    print(f" сделок: {total} | прибыльных: {len(wins)} ({win_rate:.0f}%) | убыточных: {len(losses)}")
    print(f" суммарно пунктов: {total_pnl:.1f} | средняя прибыль: {avg_win:.1f} | средний убыток: {avg_loss:.1f}")


# -----------------------------------------------------------------------------
# Главный цикл
# -----------------------------------------------------------------------------
def main() -> None:
    print(f"Бэктест гибридной стратегии по {TICKER}")
    print("=" * 70)
    
    df = load_all_trades(TICKER)
    if df.empty:
        print(f"Нет тиковых данных по {TICKER}")
        return
        
    all_trades = []
    
    for day, day_df in df.groupby("day"):
        bars = build_bars(day_df)
        bars = add_indicators(bars)
        bars = add_phase_filters(bars)
        day_trades = run_day(bars)
        
        for t in day_trades:
            t["day"] = day
        all_trades.extend(day_trades)
        
        print()
        print(f"День: {day} | баров: {len(bars)} | сделок: {len(day_trades)}")
        
        for t in day_trades:
            sub_strength = f"{t['sub']} ({t['strength']})"
            print(
                f"  {t['time']} | {sub_strength:<16} | {t['dir']:<5} | "
                f"вход {t['entry']:.0f} | {t['pnl']:+.1f} пт | выход: {t['exit']}"
            )
            
    print()
    print("=" * 70)
    print("ИТОГОВАЯ СТАТИСТИКА (в пунктах на 1 контракт)")
    print("=" * 70)
    
    trend_trades = [t for t in all_trades if t["type"] == "trend"]
    reversal_pure = [t for t in all_trades if t["sub"] == "reversal"]
    reversal_trend = [t for t in all_trades if t["sub"] == "reversal_to_trend"]
    
    print()
    print_stats("ТРЕНДОВЫЕ входы", trend_trades)
    print()
    print_stats("РАЗВОРОТНЫЕ входы (чистый возврат к VWAP)", reversal_pure)
    print()
    print_stats("РАЗВОРОТ с переходом в ТРЕНД", reversal_trend)
    print()
    print_stats("ВСЕ сделки вместе", all_trades)
    
    # Разбивка разворотов по силе сигмы
    rev_all = reversal_pure + reversal_trend
    rev_s2 = [t for t in rev_all if t["strength"] == "s2"]
    rev_s3 = [t for t in rev_all if t["strength"] == "s3"]
    
    print()
    print("-" * 70)
    print("Развороты по глубине входа:")
    print_stats("  от 2-й сигмы", rev_s2)
    print_stats("  от 3-й сигмы", rev_s3)
    
    print()
    print("=" * 70)
    print("Напоминание: это отладочный прогон механики на малом объёме данных.")
    print("Результат иллюстрирует логику, но не доказывает прибыльность.")
    print("Издержки и проскальзывание не учтены по вашему решению.")
    print("=" * 70)


if __name__ == "__main__":
    main()