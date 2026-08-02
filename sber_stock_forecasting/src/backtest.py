import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import logging
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def run_backtest(df, predictions, horizon, commission=0.0005, slippage=0.001):
    """Запускает симулятор торговли на основе предсказаний модели."""
    bt_df = df[['date', 'close']].copy()
    bt_df['signal'] = predictions
    bt_df['position'] = bt_df['signal'].shift(1).fillna(0)
    
    bt_df['market_return'] = bt_df['close'].pct_change()
    bt_df['trade'] = bt_df['position'].diff().abs().fillna(0)
    bt_df['costs'] = bt_df['trade'] * (commission + slippage)
    bt_df['strategy_return'] = (bt_df['position'] * bt_df['market_return']) - bt_df['costs']
    
    bt_df['cumulative_market'] = (1 + bt_df['market_return']).cumprod()
    bt_df['cumulative_strategy'] = (1 + bt_df['strategy_return']).cumprod()
    bt_df['horizon'] = horizon
    
    return bt_df


def calculate_metrics(bt_df):
    """Рассчитывает ключевые метрики эффективности стратегии."""
    strategy_returns = bt_df['strategy_return'].dropna()
    sharpe = np.sqrt(252) * strategy_returns.mean() / strategy_returns.std() if strategy_returns.std() != 0 else 0
    
    cumulative = bt_df['cumulative_strategy']
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    max_drawdown = drawdown.min()
    
    return {
        'Total Return': bt_df['cumulative_strategy'].iloc[-1] - 1,
        'Market Return': bt_df['cumulative_market'].iloc[-1] - 1,
        'Sharpe Ratio': sharpe,
        'Max Drawdown': max_drawdown
    }


def print_trading_signals(df, predictions, horizon, date_range=None, top_n=None):
    """
    Выводит торговые сигналы (покупка/продажа) за указанный период или последние N дней.
    
    Args:
        df (pd.DataFrame): DataFrame с данными.
        predictions (np.array): Предсказания модели.
        horizon (int): Горизонт предсказания.
        date_range (tuple): Кортеж (start_date, end_date) в формате 'YYYY-MM-DD'.
        top_n (int): Количество последних сигналов для вывода (если date_range не указан).
    """
    signals_df = df[['date', 'close']].copy()
    signals_df['prediction'] = predictions
    signals_df['signal'] = np.where(predictions == 1, 'BUY', 'SELL')
    
    # Добавляем информацию о смене сигнала
    signals_df['prev_signal'] = signals_df['signal'].shift(1)
    signals_df['action'] = ''
    signals_df.loc[signals_df['signal'] != signals_df['prev_signal'], 'action'] = 'NEW SIGNAL'
    
    # Фильтрация по датам или последним N записям
    if date_range is not None:
        start_date = pd.to_datetime(date_range[0])
        end_date = pd.to_datetime(date_range[1])
        filtered_df = signals_df[(signals_df['date'] >= start_date) & (signals_df['date'] <= end_date)]
        period_str = f"период {date_range[0]} по {date_range[1]}"
    elif top_n is not None:
        filtered_df = signals_df.tail(top_n)
        period_str = f"последние {top_n} дней"
    else:
        filtered_df = signals_df
        period_str = "все данные"
    
    logging.info(f"\n{'='*80}")
    logging.info(f"ТОРГОВЫЕ СИГНАЛЫ (Horizon: {horizon} Day) - {period_str}")
    logging.info(f"{'='*80}")
    logging.info(f"{'Дата':<12} | {'Цена':<10} | {'Сигнал':<6} | {'Действие':<12} | {'Прогноз на':<15}")
    logging.info(f"{'-'*12} | {'-'*10} | {'-'*6} | {'-'*12} | {'-'*15}")
    
    for idx, row in filtered_df.iterrows():
        action_str = row['action'] if row['action'] else ''
        # Показываем, на какую дату предсказание (текущая дата + horizon дней)
        forecast_date = row['date'] + pd.Timedelta(days=horizon)
        logging.info(f"{row['date'].strftime('%Y-%m-%d'):<12} | {row['close']:<10.2f} | {row['signal']:<6} | {action_str:<12} | {forecast_date.strftime('%Y-%m-%d'):<15}")
    
    # Статистика сигналов
    if len(filtered_df) > 0:
        buy_count = (filtered_df['signal'] == 'BUY').sum()
        sell_count = (filtered_df['signal'] == 'SELL').sum()
        total_signals = len(filtered_df)
        
        logging.info(f"\nСтатистика сигналов за период:")
        logging.info(f"  Всего дней: {total_signals}")
        logging.info(f"  Сигналов BUY: {buy_count} ({buy_count/total_signals*100:.1f}%)")
        logging.info(f"  Сигналов SELL: {sell_count} ({sell_count/total_signals*100:.1f}%)")
        
        # Количество смен сигналов
        new_signals = (filtered_df['action'] == 'NEW SIGNAL').sum()
        logging.info(f"  Смен сигнала: {new_signals}")
    else:
        logging.info("\nНет данных за указанный период!")
    
    logging.info(f"{'='*80}\n")


def plot_backtest_results(bt_df_1d, bt_df_5d, save_path='reports/backtest_comparison.png'):
    """Строит сравнительный график кумулятивной доходности для 1d и 5d стратегий."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    plt.figure(figsize=(14, 8))
    plt.plot(bt_df_1d['date'], bt_df_1d['cumulative_strategy'], label='Strategy 1-Day', color='blue')
    plt.plot(bt_df_5d['date'], bt_df_5d['cumulative_strategy'], label='Strategy 5-Day', color='green')
    plt.plot(bt_df_1d['date'], bt_df_1d['cumulative_market'], label='Buy & Hold', color='gray', linestyle='--')
    
    plt.title('Cumulative Returns Comparison: 1-Day vs 5-Day Horizon')
    plt.ylabel('Growth of 1 RUB')
    plt.xlabel('Date')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    logging.info(f"Сравнительный график бэктеста сохранен в {save_path}")


def plot_feature_importance(model, feature_names, horizon, save_path='reports'):
    """Строит и сохраняет график важности признаков для модели CatBoost."""
    os.makedirs(save_path, exist_ok=True)
    
    importances = model.get_feature_importance(prettified=True)
    importances = importances.sort_values(by='Importances', ascending=True)
    
    top_features = importances.tail(15)
    
    plt.figure(figsize=(10, 8))
    plt.barh(top_features['Feature Id'], top_features['Importances'], color='teal')
    plt.title(f'Top 15 Feature Importance (Horizon: {horizon} Day)')
    plt.xlabel('Importance Score')
    plt.ylabel('Feature')
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    
    file_path = os.path.join(save_path, f'feature_importance_{horizon}d.png')
    plt.savefig(file_path, dpi=300)
    plt.close()
    logging.info(f"График важности признаков ({horizon}d) сохранен в {file_path}")


def generate_report(bt_df_1d, bt_df_5d):
    """Формирует и выводит в лог итоговый сравнительный отчет."""
    metrics_1d = calculate_metrics(bt_df_1d)
    metrics_5d = calculate_metrics(bt_df_5d)
    
    logging.info("--- BACKTEST REPORT COMPARISON ---")
    logging.info(f"{'Metric':<15} | {'1-Day Strategy':<15} | {'5-Day Strategy':<15}")
    logging.info("-" * 55)
    for key in metrics_1d.keys():
        logging.info(f"{key:<15} | {metrics_1d[key]:<15.4f} | {metrics_5d[key]:<15.4f}")
    logging.info("----------------------------------")