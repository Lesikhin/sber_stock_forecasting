import pandas as pd
import os
import requests
from dotenv import load_dotenv
def collect_facts(data, lookback=10):
    """Собирает численные факты по последнему торговому дню.
    На вход подаётся таблица, уже прошедшая через compute_channels,
    то есть с колонками atr, middle, upper, lower. Возвращается словарь
    фактов, который дальше передаётся языковой модели как исходные данные.
    """
    # Берём строки, где канал уже посчитан, чтобы не работать с пустыми значениями.
    ready = data.dropna(subset=["middle", "upper", "lower", "atr"]).reset_index(drop=True)
    last = ready.iloc[-1]
    prev = ready.iloc[-2]
    close = float(last["close"])
    prev_close = float(prev["close"])
    change_pts = close - prev_close
    change_pct = change_pts / prev_close * 100
    middle = float(last["middle"])
    upper = float(last["upper"])
    lower = float(last["lower"])
    atr = float(last["atr"])
    # Насколько цена отстоит от средней линии, измеряем в единицах ATR.
    dist_from_mid_atr = (close - middle) / atr if atr else 0.0
    # Положение цены относительно канала, простая словесная метка.
    if close > upper:
        position = "выше верхней границы"
    elif close < lower:
        position = "ниже нижней границы"
    elif close >= middle:
        position = "в верхней половине канала"
    else:
        position = "в нижней половине канала"
    # Направление средней линии за пять дней это грубый признак тренда.
    ma_prev = float(ready.iloc[-6]["middle"])
    ma_slope = middle - ma_prev
    if ma_slope > 0:
        trend = "восходящий"
    elif ma_slope < 0:
        trend = "нисходящий"
    else:
        trend = "боковой"
    # Динамика волатильности: сравниваем текущий ATR со средним за lookback дней.
    atr_window = ready["atr"].iloc[-lookback:]
    atr_avg = float(atr_window.mean())
    if atr > atr_avg * 1.05:
        vol_state = "растёт"
    elif atr < atr_avg * 0.95:
        vol_state = "снижается"
    else:
        vol_state = "стабильна"
    # Объём последнего дня относительно среднего за lookback дней.
    vol_window = ready["volume"].iloc[-lookback:]
    vol_avg = float(vol_window.mean())
    last_volume = float(last["volume"])
    vol_ratio = last_volume / vol_avg if vol_avg else 0.0
    # Сводка за последние lookback дней: сколько закрытий вверх и вниз.
    recent = ready.iloc[-lookback:]
    up_days = int((recent["close"].diff() > 0).sum())
    down_days = int((recent["close"].diff() < 0).sum())
    facts = {
        "date": str(last["begin"].date()),
        "contract": str(last["contract"]),
        "close": round(close, 2),
        "change_pts": round(change_pts, 2),
        "change_pct": round(change_pct, 2),
        "middle": round(middle, 2),
        "upper": round(upper, 2),
        "lower": round(lower, 2),
        "atr": round(atr, 2),
        "dist_from_mid_atr": round(dist_from_mid_atr, 2),
        "position": position,
        "trend": trend,
        "ma_slope": round(ma_slope, 2),
        "vol_state": vol_state,
        "atr_avg": round(atr_avg, 2),
        "vol_ratio": round(vol_ratio, 2),
        "up_days": up_days,
        "down_days": down_days,
        "lookback": lookback,
    }
    return facts
SYSTEM_PROMPT = """Ты — финансовый аналитик по срочному рынку Московской биржи.
Твоя задача — составить детальный ежедневный аналитический разбор по непрерывному
фьючерсу на акции Сбербанка на основе численных данных, которые тебе передают.
СТРОГИЕ ПРАВИЛА.
1. Используй ТОЛЬКО те числа и факты, которые переданы во входных данных.
   Категорически запрещено выдумывать цены, уровни, новости, проценты или любые
   другие данные, которых нет во входных фактах. Если чего-то нет — не упоминай это.
2. Ты НЕ даёшь прямых торговых указаний в форме «купи» или «продай». Вместо этого
   ты описываешь рыночную картину, баланс сил, риски и сценарии. Итоговое решение
   принимает трейдер, а не ты.
3. Все выводы должны логически следовать из переданных чисел. Каждый тезис
   опирай на конкретный факт из входных данных.
4. Разбор должен быть детальным и структурированным, на русском языке.
СТРУКТУРА РАЗБОРА.
— Итог дня: цена закрытия, изменение за день в пунктах и процентах.
— Положение в канале: где цена относительно средней линии и границ, на сколько
  ATR она отстоит от центра, что это означает.
— Тренд: направление средней линии и как его трактовать.
— Волатильность: текущий ATR, его динамика, что это говорит о рынке.
— Активность: объём последнего дня относительно среднего, наличие всплеска.
— Баланс последних дней: соотношение растущих и падающих дней за период наблюдения.
— Сценарии и риски: какие развития событий вероятны, на что обратить внимание,
  где повышенный риск. Без прямых указаний на сделку.
Пиши профессионально, спокойно, без лишнего пафоса и без обещаний прибыли.
Не используй сложное форматирование, только связный текст с абзацами."""
def build_user_message(facts: dict) -> str:
    """Формирует текстовое сообщение с фактами для аналитического разбора."""
    lines = [
        "Данные по итогам торгового дня. Используй только эти числа.",
        "",
        f"Дата: {facts['date']}",
        f"Активный контракт: {facts['contract']}",
        f"Цена закрытия: {facts['close']} пунктов",
        f"Изменение за день: {facts['change_pts']} пунктов, {facts['change_pct']} процентов",
        "",
        "Канал и волатильность.",
        f"Средняя линия канала: {facts['middle']}",
        f"Верхняя граница канала: {facts['upper']}",
        f"Нижняя граница канала: {facts['lower']}",
        f"Текущий ATR: {facts['atr']}",
        f"Средний ATR за последние {facts['lookback']} дней: {facts['atr_avg']}",
        f"Динамика волатильности: {facts['vol_state']}",
        f"Положение цены относительно канала: {facts['position']}",
        f"Отклонение цены от средней линии в единицах ATR: {facts['dist_from_mid_atr']}",
        "",
        "Тренд и активность.",
        f"Направление средней линии: {facts['trend']}",
        f"Изменение средней линии за пять дней: {facts['ma_slope']} пунктов",
        f"Объём последнего дня относительно среднего за {facts['lookback']} дней: {facts['vol_ratio']}",
        "",
        f"Баланс за последние {facts['lookback']} дней.",
        f"Дней с закрытием вверх: {facts['up_days']}",
        f"Дней с закрытием вниз: {facts['down_days']}",
        "",
        "Составь детальный аналитический разбор по заданной структуре.",
    ]
    
    return "\n".join(lines)
def generate_report(facts: dict, temperature: float = 0.3, max_tokens: int = 2000) -> str:
    """Генерирует аналитический отчет с помощью YandexGPT."""
    load_dotenv()
    
    folder_id = os.getenv("YANDEX_FOLDER_ID")
    api_key = os.getenv("YANDEX_API_KEY")
    
    if not folder_id or not api_key:
        raise RuntimeError(
            "Не найдены YANDEX_FOLDER_ID или YANDEX_API_KEY. "
            "Проверьте файл .env в корне проекта."
        )

    url = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"
    
    headers = {
        "Authorization": f"Api-Key {api_key}",
        "Content-Type": "application/json",
    }
    
    payload = {
        "modelUri": f"gpt://{folder_id}/yandexgpt/latest",
        "completionOptions": {
            "stream": False,
            "temperature": temperature,
            "maxTokens": int(max_tokens),  # Важно: API ожидает целое число, а не строку
        },
        "messages": [
            {"role": "system", "text": SYSTEM_PROMPT},
            {"role": "user", "text": build_user_message(facts)},
        ],
    }

    response = requests.post(url, headers=headers, json=payload, timeout=60)
    response.raise_for_status()
    
    data = response.json()
    
    # Извлекаем текст ответа
    text = data["result"]["alternatives"][0]["message"]["text"]
    return text