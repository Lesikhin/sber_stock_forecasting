import logging
from src.data.futures_stitcher import build_continuous
from src.data.storage import ParquetStorage

def main():
    # Настраиваем логирование
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
    )
    
    logging.info("Начинаю сборку непрерывного ряда фьючерсов...")
    continuous = build_continuous()
    
    # Используем logging вместо print для единообразия
    if continuous.empty:
        logging.warning("Данные не собраны (DataFrame пуст). Завершаю работу.")
        return
        
    logging.info("Сохраняю данные в Parquet...")
    storage = ParquetStorage("data")
    storage.save(continuous, "SBER_continuous", 24)
    
    logging.info("Готово. Итоговых строк: %d", len(continuous))
    
    # Выводим информацию о данных
    print("\n--- Первые 10 строк ---")
    print(continuous.head(10))
    
    print("\n--- Последние 10 строк ---")
    print(continuous.tail(10))
    
    # Безопасная проверка: убеждаемся, что колонка 'close' существует, 
    # чтобы избежать KeyError, если структура данных вдруг изменится
    if "close" in continuous.columns:
        print(f"\nМинимальный close: {continuous['close'].min():.2f}")
    else:
        logging.warning("Колонка 'close' не найдена в итоговом DataFrame.")

# ИСПРАВЛЕНИЕ ЗДЕСЬ: двойные подчеркивания
if __name__ == "__main__":
    main()