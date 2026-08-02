import pandas as pd
def compute_atr(df, period=14):
    """Считает ATR, средний истинный диапазон, за period дней.
    Истинный диапазон дня это максимум из трёх величин:
    размах дня, разрыв вверх от прошлого закрытия, разрыв вниз от него.
    ATR это скользящее среднее истинного диапазона.
    """
    result = df.copy()
    prev_close = result["close"].shift(1)
    range_hl = result["high"] - result["low"]
    range_hc = (result["high"] - prev_close).abs()
    range_lc = (result["low"] - prev_close).abs()
    # Истинный диапазон это максимум из трёх диапазонов по каждой строке.
    true_range = pd.concat([range_hl, range_hc, range_lc], axis=1).max(axis=1)
    result["true_range"] = true_range
    result["atr"] = true_range.rolling(window=period, min_periods=period).mean()
    return result
def compute_channels(df, ma_period=20, atr_period=14, mult=2.0):
    """Строит каналы на основе средней линии и ATR.
    Средняя линия это скользящее среднее закрытия за ma_period дней.
    Верхняя и нижняя границы отстоят от средней на mult умножить на ATR.
    """
    result = compute_atr(df, period=atr_period)
    result["middle"] = result["close"].rolling(
        window=ma_period, min_periods=ma_period
    ).mean()
    result["upper"] = result["middle"] + mult * result["atr"]
    result["lower"] = result["middle"] - mult * result["atr"]
    return result
