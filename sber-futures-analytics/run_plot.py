import logging
import matplotlib.pyplot as plt
import pandas as pd
from src.analytics.indicators import compute_channels
def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
    )
    path = "data/SBER_continuous_24m.parquet"
    df = pd.read_parquet(path)
    df = df.sort_values("begin").reset_index(drop=True)
    logging.info("Загружено строк: %s", len(df))
    data = compute_channels(df, ma_period=20, atr_period=14, mult=2.0)
    ready = data.dropna(subset=["middle", "upper", "lower"])
    above = (ready["close"] > ready["upper"]).sum()
    below = (ready["close"] < ready["lower"]).sum()
    logging.info("Дней с данными по каналу: %s", len(ready))
    logging.info("Закрытий выше верхней границы: %s", above)
    logging.info("Закрытий ниже нижней границы: %s", below)
    logging.info("Средний ATR: %.2f", ready["atr"].mean())
    fig, axes = plt.subplots(
        2, 1, figsize=(16, 9), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    ax = axes[0]
    ax.plot(data["begin"], data["close"], linewidth=1.0, color="black", label="Close")
    ax.plot(data["begin"], data["middle"], linewidth=1.0, color="blue", label="Средняя линия")
    ax.plot(data["begin"], data["upper"], linewidth=0.9, color="red", label="Верхняя граница")
    ax.plot(data["begin"], data["lower"], linewidth=0.9, color="green", label="Нижняя граница")
    ax.fill_between(data["begin"], data["lower"], data["upper"], color="gray", alpha=0.12)
    ax.set_title("SBER непрерывный фьючерс, каналы на ATR")
    ax.set_ylabel("Цена, пункты")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    ax2 = axes[1]
    ax2.plot(data["begin"], data["atr"], linewidth=1.0, color="purple")
    ax2.set_ylabel("ATR")
    ax2.set_xlabel("Дата")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    out_path = "data/SBER_channels.png"
    fig.savefig(out_path, dpi=130)
    logging.info("График сохранён: %s", out_path)
    plt.show()
if __name__ == "__main__":
    main()