import logging
import pandas as pd
from pathlib import Path

from src.analytics.indicators import compute_channels
from src.analytics.report_builder import collect_facts, generate_report

def main():
    # 1. Настройка логирования (исправлены кавычки и форматирование)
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

    # 4. Запрос к LLM
    logging.info("Запрашиваю разбор у YandexGPT...")
    report = generate_report(facts)

    # 5. Вывод в консоль (используем f-строки для чистоты кода)
    print()
    print("=" * 70)
    print("ЕЖЕДНЕВНЫЙ РАЗБОР ПО ФЬЮЧЕРСУ SBER")
    print(f"Дата данных: {facts['date']} | Контракт: {facts['contract']}")
    print("=" * 70)
    print()
    print(report)
    print()
    print("=" * 70)

    # 6. Сохранение отчета в файл
    # Гарантируем, что папка data существует, чтобы не было ошибки при записи
    Path("data").mkdir(parents=True, exist_ok=True)
    
    out_path = f"data/report_{facts['date']}.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"Ежедневный разбор по фьючерсу SBER\n")
        f.write(f"Дата данных: {facts['date']} | Контракт: {facts['contract']}\n")
        f.write("=" * 70 + "\n\n")
        f.write(report + "\n")
        
    logging.info("Отчёт сохранён: %s", out_path)


# 7. Точка входа в программу (исправлены подчеркивания и кавычки)
if __name__ == "__main__":
    main()
    