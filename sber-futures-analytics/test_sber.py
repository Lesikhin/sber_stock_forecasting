import pandas as pd
import sys
# --- Настройки ---
TICK_FILE = "sb.txt"   # имя твоего файла с тиками, поменяй при необходимости
BAR_SECONDS = 300           # 5-минутные бары
LAST_BARS = 150               # сколько последних баров вывести
SIGMA_WINDOW = 60           # окно для VWAP-сигм (в барах), подстрой при желании
def parse_tick_line(line):
    """Разбирает строку тика, устойчиво к лишним запятым и позиции стороны."""
    parts = line.strip().split(",")
    if len(parts) < 5:
        return None
    time_str = parts[1].strip()
    # Сторону ищем по содержимому, а не по номеру столбца.
    if "Купля" in line:
        side = "Купля"
    elif "Продажа" in line:
        side = "Продажа"
    else:
        return None
    # Цена и объём: цена в 4-м поле, объём в 5-м.
    price_str = parts[3].replace(" ", "").replace("\xa0", "").strip()
    vol_str = parts[4].replace(" ", "").replace("\xa0", "").strip()
    try:
        price = float(price_str)
        volume = float(vol_str)
    except ValueError:
        return None
    return {"time": time_str, "price": price, "volume": volume, "side": side}
def load_ticks(path):
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            row = parse_tick_line(line)
            if row is not None:
                rows.append(row)
    frame = pd.DataFrame(rows)
    # Время в секундах от начала дня для группировки в бары.
    t = pd.to_datetime(frame["time"], format="%H:%M:%S")
    frame["sec"] = t.dt.hour * 3600 + t.dt.minute * 60 + t.dt.second
    frame["bar_id"] = (frame["sec"] // BAR_SECONDS) * BAR_SECONDS
    # Знак дельты по стороне сделки.
    frame["signed"] = frame.apply(
        lambda r: r["volume"] if r["side"] == "Купля" else -r["volume"], axis=1
    )
    return frame
def build_bars(frame):
    bars = []
    for bar_id, part in frame.groupby("bar_id"):
        prices = part["price"].values
        vols = part["volume"].values
        bars.append({
            "bar_id": bar_id,
            "time": "%02d:%02d" % (bar_id // 3600, (bar_id % 3600) // 60),
            "open": prices[0],
            "high": prices.max(),
            "low": prices.min(),
            "close": prices[-1],
            "volume": vols.sum(),
            "delta": part["signed"].sum(),
            "turnover": (prices * vols).sum(),
        })
    bars = pd.DataFrame(bars).sort_values("bar_id").reset_index(drop=True)
    # VWAP нарастающим итогом за день.
    bars["cum_turn"] = bars["turnover"].cumsum()
    bars["cum_vol"] = bars["volume"].cumsum()
    bars["vwap"] = bars["cum_turn"] / bars["cum_vol"]
    # Стандартное отклонение close от VWAP в скользящем окне -> сигмы.
    dev = (bars["close"] - bars["vwap"])
    sigma = dev.rolling(SIGMA_WINDOW, min_periods=5).std()
    bars["s2u"] = bars["vwap"] + 2 * sigma
    bars["s2l"] = bars["vwap"] - 2 * sigma
    # ADX по Уайлдеру, период 14.
    bars["adx"] = compute_adx(bars, 14)
    return bars
def compute_adx(bars, period):
    high = bars["high"]
    low = bars["low"]
    close = bars["close"]
    up = high.diff()
    down = -low.diff()
    plus_dm = ((up > down) & (up > 0)) * up
    minus_dm = ((down > up) & (down > 0)) * down
    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    adx = dx.ewm(alpha=1 / period, adjust=False).mean()
    return adx
def main():
    path = sys.argv[1] if len(sys.argv) > 1 else TICK_FILE
    frame = load_ticks(path)
    bars = build_bars(frame)
    tail = bars.tail(LAST_BARS)
    print("время | open | high | low | close | объём | дельта | VWAP | s2u | s2l | ADX")
    for _, b in tail.iterrows():
        print(
            "%s | %.0f | %.0f | %.0f | %.0f | %.0f | %.0f | %.0f | %.0f | %.0f | %.0f"
            % (b["time"], b["open"], b["high"], b["low"], b["close"],
               b["volume"], b["delta"], b["vwap"],
               b["s2u"] if pd.notna(b["s2u"]) else 0,
               b["s2l"] if pd.notna(b["s2l"]) else 0,
               b["adx"] if pd.notna(b["adx"]) else 0)
        )
if __name__ == "__main__":
    main()