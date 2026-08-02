"""Точка входа. На текущем этапе выполняет загрузку истории с MOEX."""
import logging
from src.data.config_loader import load_config
from src.data.moex_loader import MoexDataLoader
from src.data.storage import ParquetStorage
def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
def main() -> None:
    configure_logging()
    config = load_config()
    loader = MoexDataLoader(config)
    storage = ParquetStorage(config.data.storage_path)
    # Основной внутридневной таймфрейм для последующей сборки кластеров.
    intraday = loader.load_candles(config.data.candles_interval)
    storage.save(intraday, config.instrument.ticker, config.data.candles_interval)
    # Дневные и недельные свечи нужны для построения каналов.
    daily = loader.load_candles(config.data.daily_interval)
    storage.save(daily, config.instrument.ticker, config.data.daily_interval)
    print(f"Загружено внутридневных свечей: {len(intraday)}")
    print(f"Загружено дневных свечей: {len(daily)}")
if __name__ == "__main__":
    main()