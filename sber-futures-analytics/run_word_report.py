import logging
import pandas as pd

from src.analytics.indicators import compute_channels
from src.analytics.report_builder import collect_facts, generate_report
from src.analytics.word_report import build_both_charts, build_word_report


def main():
    # 1. Настройка логирования (исправлена оборванная строка format)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
    )

    # 2. Загрузка данных
    path = "data/SBER_continuous_24m.parquet"
    df = pd.read_parquet(path)
    df = df.sort_values("begin").reset_index(drop=True)
    logging.info("Загружено строк: %s", len(df))

    # 3. Расчет индикаторов и сбор фактов
    data = compute_channels(df, ma_period=20, atr_period=14, mult=2.0)
    facts = collect_facts(data, lookback=10)
    logging.info("Факты собраны за дату: %s", facts["date"])

    # 4. Построение графиков
    logging.info("Строю графики...")
    full_chart, recent_chart = build_both_charts(data, facts["date"])
    logging.info("Графики готовы: %s | %s", full_chart, recent_chart)

    # 5. Запрос к LLM
    logging.info("Запрашиваю разбор у YandexGPT...")
    report_text = generate_report(facts)
    logging.info("Разбор получен, длина текста: %s символов", len(report_text))

    # 6. Генерация Word-отчета (используем f-строку для чистоты кода)
    out_path = f"data/analytics_note_{facts['date']}.docx"
    build_word_report(facts, report_text, full_chart, recent_chart, out_path)
    logging.info("Записка Word сохранена: %s", out_path)

    # 7. Финальный вывод в консоль
    print()
    print("=" * 50)
    print("Готово. Аналитическая записка сформирована.")
    print("Файл:", out_path)
    print("=" * 50)


# 8. Точка входа в программу (исправлены подчеркивания и кавычки)
# Этот блок должен быть в самом конце файла, вне функции main()
if __name__ == "__main__":
    main()