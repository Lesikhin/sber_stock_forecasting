import pandas as pd
import numpy as np
import logging
import os
import sys
from datetime import datetime

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import fetch_moex_data, load_dividend_data
from src.feature_engineer import prepare_features, remove_multicollinear_features
from src.model import train_models, save_models, get_feature_columns
from src.backtest import run_backtest, plot_backtest_results, plot_feature_importance, generate_report, print_trading_signals
from src.analysis import generate_analysis_report

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

import json
import os

def load_geopolitical_events(file_path='data/external/geo_events.json'):
    """
    Загружает геополитические события из JSON-файла.
    Если файл не найден, возвращается к мок-данным (fallback).
    """
    # Абсолютный путь относительно корня проекта
    abs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), file_path)
    
    if not os.path.exists(abs_path):
        logging.warning(f"Файл {abs_path} не найден. Используются мок-данные.")
        return _get_mock_geopolitics()
    
    try:
        with open(abs_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        df = pd.DataFrame(data['events'])
        df['date'] = pd.to_datetime(df['date'])
        logging.info(f"Успешно загружено {len(df)} геополитических событий из {file_path}")
        return df
        
    except Exception as e:
        logging.error(f"Ошибка при чтении JSON файла {file_path}: {e}. Используются мок-данные.")
        return _get_mock_geopolitics()

def _get_mock_geopolitics():
    """Резервная функция с мок-данными на случай отсутствия файла."""
    data = {
        'date': ['2022-02-24', '2022-03-11', '2022-09-21', '2023-05-10', '2024-06-15'],
        'event_type': ['MILITARY', 'SANCTIONS', 'DOMESTIC_POLICY', 'MACRO_POLICY', 'SANCTIONS'],
        'impact_score': [-9, -7, -5, -3, -4],
        'decay_days': [15, 30, 10, 5, 20],
        'description': [
            'Start of geopolitical conflict',
            'New sectoral sanctions announced',
            'Mobilization announcement',
            'Key rate hike by Central Bank',
            'New restrictions on financial sector'
        ]
    }
    return pd.DataFrame(data)

def main():
    """Главная точка входа. Оркестрирует загрузку данных, обучение и бэктест."""
    logging.info("Запуск пайплайна прогнозирования акций Сбербанка (Multi-Horizon)...")

    # 1. Загрузка данных
    current_date = datetime.now().strftime('%Y-%m-%d')
    df = fetch_moex_data(ticker='SBER', start_date='2018-01-01', end_date=current_date)
    
    div_df = load_dividend_data()
    geo_df = load_geopolitical_events()
    #geo_df = load_mock_geopolitics()

    # 2. Генерация признаков
    df = prepare_features(df, div_df, geo_df)

    # Получаем все признаки перед удалением мультиколлинеарности
    all_feature_cols = [col for col in df.columns if col not in ['date', 'target_return_1', 'target_direction_1', 'target_return_5', 'target_direction_5']]
    
    # 3. Удаление мультиколлинеарных признаков
    feature_cols = remove_multicollinear_features(df, all_feature_cols, threshold=0.95)

    # Разделение на train и test (последние 20% данных для теста)
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    logging.info(f"Размер данных: Всего={len(df)}, Train={len(train_df)}, Test={len(test_df)}")
    logging.info(f"Период тестирования: с {test_df['date'].min().date()} по {test_df['date'].max().date()}")
    logging.info(f"Количество признаков после удаления мультиколлинеарности: {len(feature_cols)}")

    # 4. Обучение моделей для горизонтов 1 и 5 дней
    horizons = [1, 5]
    models = train_models(train_df, horizons=horizons, feature_cols=feature_cols)
    save_models(models)

    # 5. Предсказание и бэктест для каждого горизонта
    X_test = test_df[feature_cols]
    
    bt_results = {}
    
    for h in horizons:
        logging.info(f"\nГенерация предсказаний и бэктест для горизонта {h} день...")
        predictions = models[h].predict(X_test)
        
        # Вывод торговых сигналов за последние 5 дней тестовой выборки
        print_trading_signals(test_df, predictions, horizon=h, top_n=5)
        
        bt_results[h] = run_backtest(test_df, predictions, horizon=h)
        
        # Анализ важности признаков
        plot_feature_importance(models[h], feature_cols, horizon=h, save_path='reports')

    # 6. Сравнительный отчет и визуализация
    generate_report(bt_results[1], bt_results[5])
    plot_backtest_results(bt_results[1], bt_results[5], save_path='reports/backtest_comparison.png')

    # 7. ПРОГНОЗ НА БЛИЖАЙШИЙ ТОРГОВЫЙ ДЕНЬ (Out-of-sample prediction)
    logging.info("\n" + "="*80)
    logging.info("ПРОГНОЗ НА БЛИЖАЙШИЙ ТОРГОВЫЙ ДЕНЬ (3 августа 2026)")
    logging.info("="*80)

    # Берем самую последнюю строку из полного датасета (последний известный торговый день)
    last_row = df.iloc[[-1]]
    last_date = last_row['date'].values[0]
    last_close = last_row['close'].values[0]

    logging.info(f"Дата последнего доступного дня: {last_date}")
    logging.info(f"Цена закрытия: {last_close:.2f}")
    logging.info(f"Сегодня: 2 августа 2026 (Воскресенье), биржа закрыта.\n")

    X_next = last_row[feature_cols]

    for h in horizons:
        pred = models[h].predict(X_next)[0]
        signal = "BUY (Покупать/Держать)" if pred == 1 else "SELL (Продавать/Кэш)"
        
        if h == 1:
            target_date = "3 августа 2026 (Понедельник)"
            description = "Краткосрочный сигнал на открытие"
        else:
            target_date = "3-7 августа 2026 (Неделя)"
            description = "Среднесрочный тренд на неделю"

        logging.info(f"  Горизонт {h} день: {signal}")
        logging.info(f"  Прогноз на: {target_date}")
        logging.info(f"  Тип: {description}\n")

    logging.info("Важно: Прогноз на 7 августа требует данных за 3-6 августа.")
    logging.info("Он станет доступен только после закрытия торгов 6 августа.")
    logging.info("="*80 + "\n")

    # 8. Глубокий аналитический отчет (корреляции + SHAP)
    logging.info("\n\n")
    generate_analysis_report(test_df, models, feature_cols, horizons=horizons, save_dir='reports')

    logging.info("Пайплайн успешно завершен. Проверьте папку reports/")

if __name__ == '__main__':
    main()