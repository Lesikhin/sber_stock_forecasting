import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def remove_multicollinear_features(df, feature_cols, threshold=0.95):
    """
    Удаляет мультиколлинеарные признаки на основе корреляционной матрицы.
    
    Args:
        df (pd.DataFrame): DataFrame с признаками.
        feature_cols (list): Список колонок-признаков.
        threshold (float): Порог корреляции для удаления (по умолчанию 0.95).
        
    Returns:
        list: Список колонок после удаления мультиколлинеарных признаков.
    """
    logging.info(f"Начало удаления мультиколлинеарных признаков (порог={threshold})...")
    
    # Вычисляем корреляционную матрицу
    corr_matrix = df[feature_cols].corr().abs()
    
    # Выбираем верхний треугольник матрицы (без диагонали)
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    
    # Находим признаки с корреляцией выше порога
    to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
    
    # Оставляем только признаки, которые не нужно удалять
    remaining_features = [f for f in feature_cols if f not in to_drop]
    
    logging.info(f"Удалено {len(to_drop)} мультиколлинеарных признаков:")
    for feature in to_drop:
        logging.info(f"  - {feature}")
    
    logging.info(f"Осталось {len(remaining_features)} признаков")
    
    return remaining_features


def calculate_target(df, horizons=[1, 5]):
    """Рассчитывает целевые переменные для нескольких горизонтов предсказания."""
    for h in horizons:
        df[f'target_return_{h}'] = np.log(df['close'].shift(-h) / df['close'])
        df[f'target_direction_{h}'] = (df[f'target_return_{h}'] > 0).astype(int)
    return df


def add_calendar_features(df):
    """Добавляет календарные признаки, включая эффект пятницы и налоговые периоды."""
    df['dayofweek'] = df['date'].dt.dayofweek
    df['dayofmonth'] = df['date'].dt.day
    df['month'] = df['date'].dt.month
    df['dayofyear'] = df['date'].dt.dayofyear

    df['dayofweek_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 5)
    df['dayofweek_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 5)
    df['dayofyear_sin'] = np.sin(2 * np.pi * df['dayofyear'] / 365)
    df['dayofyear_cos'] = np.cos(2 * np.pi * df['dayofyear'] / 365)

    df['is_friday'] = (df['dayofweek'] == 4).astype(int)
    df['is_monday'] = (df['dayofweek'] == 0).astype(int)
    df['is_tax_period_end'] = ((df['dayofmonth'] >= 20) & (df['dayofmonth'] <= 28)).astype(int)
    return df


def add_dividend_features(df, div_df):
    """Генерирует признаки на основе реальных данных о дивидендах."""
    df['days_since_ex_div'] = 999.0
    df['dividend_amount'] = 0.0
    df['days_since_payment'] = 999.0
    df['div_payment_inflow_score'] = 0.0

    for _, div_row in div_df.iterrows():
        ex_date = div_row['ex_dividend_date']
        div_amount = div_row['dividend_per_share']
        payment_date = ex_date + pd.Timedelta(days=21)

        mask_ex = df['date'] >= ex_date
        if mask_ex.any():
            days_since_ex = (df.loc[mask_ex, 'date'] - ex_date).dt.days.values
            current_days = df.loc[mask_ex, 'days_since_ex_div'].values
            update_mask = days_since_ex < current_days
            
            indices_to_update = df.index[mask_ex][update_mask]
            df.loc[indices_to_update, 'days_since_ex_div'] = days_since_ex[update_mask]
            df.loc[indices_to_update, 'dividend_amount'] = div_amount

        mask_payment = df['date'] >= payment_date
        if mask_payment.any():
            days_since_pay = (df.loc[mask_payment, 'date'] - payment_date).dt.days.values
            current_days_pay = df.loc[mask_payment, 'days_since_payment'].values
            update_mask_pay = days_since_pay < current_days_pay
            
            indices_to_update_pay = df.index[mask_payment][update_mask_pay]
            df.loc[indices_to_update_pay, 'days_since_payment'] = days_since_pay[update_mask_pay]
            
            alpha_payment = 0.3
            inflow_scores = np.exp(-alpha_payment * days_since_pay[update_mask_pay])
            df.loc[indices_to_update_pay, 'div_payment_inflow_score'] = inflow_scores
            
            df.loc[df['days_since_payment'] > 30, 'div_payment_inflow_score'] = 0.0

    alpha = 0.15
    df['div_gap_recovery_score'] = np.where(
        df['days_since_ex_div'] <= 60,
        np.exp(-alpha * df['days_since_ex_div']),
        0.0
    )

    df['close_adjusted'] = df['close'].copy()
    sorted_divs = div_df.sort_values('ex_dividend_date')

    for _, div_row in sorted_divs.iterrows():
        ex_date = div_row['ex_dividend_date']
        div_amount = div_row['dividend_per_share']
        df.loc[df['date'] < ex_date, 'close_adjusted'] += div_amount

    df['return_adjusted_1d'] = df['close_adjusted'].pct_change(1)
    df['div_yield_at_ex'] = np.where(
        df['dividend_amount'] > 0,
        df['dividend_amount'] / df['close'],
        0.0
    )

    return df


def add_lag_features(df, lags=None):
    """Создает лаги для цены, доходности и объема, а также скользящие средние."""
    if lags is None:
        lags = [1, 2, 3, 5, 10, 20]

    for lag in lags:
        df[f'close_lag_{lag}'] = df['close'].shift(lag)
        df[f'return_lag_{lag}'] = df['close'].pct_change(lag)
        df[f'volume_lag_{lag}'] = df['volume'].shift(lag)

    df['close_ma_5'] = df['close'].rolling(window=5).mean()
    df['close_ma_20'] = df['close'].rolling(window=20).mean()
    df['close_ma_60'] = df['close'].rolling(window=60).mean()
    df['volatility_5'] = df['close'].pct_change().rolling(window=5).std()
    df['volatility_20'] = df['close'].pct_change().rolling(window=20).std()
    return df


def integrate_geopolitics(df, geo_df):
    """Объединяет основные данные с датасетом геополитических событий."""
    if geo_df is None or geo_df.empty:
        df['geo_shock_current'] = 0.0
        df['geo_sentiment_ma_7'] = 0.0
        return df

    geo_df['date'] = pd.to_datetime(geo_df['date'])
    shocks = []
    for current_date in df['date']:
        active_shocks = 0.0
        for _, event in geo_df.iterrows():
            days_passed = (current_date - event['date']).days
            if 0 <= days_passed <= event['decay_days']:
                decay_factor = 1.0 - (days_passed / event['decay_days'])
                active_shocks += event['impact_score'] * decay_factor
        shocks.append(active_shocks)

    df['geo_shock_current'] = shocks
    df['geo_sentiment_ma_7'] = df['geo_shock_current'].rolling(window=7, min_periods=1).mean()
    return df


def prepare_features(df, div_df, geo_df, remove_multicollinear=True):
    """Оркестрирует процесс генерации всех признаков."""
    logging.info("Начало генерации признаков...")
    df = add_calendar_features(df)
    df = add_dividend_features(df, div_df)
    df = add_lag_features(df)
    df = integrate_geopolitics(df, geo_df)
    df = calculate_target(df, horizons=[1, 5])

    initial_len = len(df)
    df = df.dropna().reset_index(drop=True)
    logging.info(f"Генерация признаков завершена. Удалено {initial_len - len(df)} строк с NaN.")
    
    return df