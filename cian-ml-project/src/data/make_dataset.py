# filepath: src/data/make_dataset.py
"""
Модуль для сбора данных с Циан и генерации моковых данных.
Содержит асинхронный парсер и генератор реалистичных данных.
"""
import asyncio
import random
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from faker import Faker

# Базовые константы
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)

# Типы ремонта
REPAIR_TYPES = ["без отделки", "косметический", "евроремонт", "дизайнерский"]

# Типы зданий
BUILDING_TYPES = ["кирпичный", "монолитный", "панельный", "блочный"]


def generate_mock_cian_data(n_samples: int = 2000, random_seed: int = 42) -> pd.DataFrame:
    """
    Генерирует реалистичные моковые данные о квартирах в Москве.
    
    Args:
        n_samples: Количество записей для генерации
        random_seed: Сид для воспроизводимости
        
    Returns:
        DataFrame с моковыми данными
    """
    np.random.seed(random_seed)
    fake = Faker("ru_RU")
    Faker.seed(random_seed)
    
    data = []
    
    for _ in range(n_samples):
        # Базовые характеристики квартиры
        rooms = np.random.choice([1, 2, 3, 4, 5], p=[0.25, 0.35, 0.25, 0.1, 0.05])
        
        # Площадь зависит от количества комнат
        if rooms == 1:
            total_area = np.random.normal(38, 8)
        elif rooms == 2:
            total_area = np.random.normal(55, 12)
        elif rooms == 3:
            total_area = np.random.normal(75, 15)
        elif rooms == 4:
            total_area = np.random.normal(95, 18)
        else:
            total_area = np.random.normal(120, 25)
        
        total_area = max(20, min(250, total_area))
        
        # Жилая и кухонная площадь
        living_area = total_area * np.random.uniform(0.55, 0.70)
        kitchen_area = total_area * np.random.uniform(0.12, 0.20)
        
        # Этаж
        total_floors = np.random.choice(
            [5, 9, 12, 16, 17, 22, 25], 
            p=[0.15, 0.25, 0.20, 0.15, 0.10, 0.10, 0.05]
        )
        floor = np.random.randint(1, total_floors + 1)
        
        # Расстояние до метро (в минутах)
        distance_to_metro_minutes = np.random.exponential(scale=12)
        distance_to_metro_minutes = min(60, max(1, distance_to_metro_minutes))
        
        # Балкон
        has_balcony = np.random.choice([True, False], p=[0.7, 0.3])
        
        # Ремонт
        repair_type = np.random.choice(REPAIR_TYPES, p=[0.15, 0.40, 0.35, 0.10])
        
        # Тип здания
        building_type = np.random.choice(BUILDING_TYPES, p=[0.30, 0.35, 0.25, 0.10])
        
        # Координаты (примерно в пределах Москвы)
        geo_lat = np.random.uniform(55.6, 55.9)
        geo_lon = np.random.uniform(37.4, 37.9)
        
        # Расчет цены (сложная формула с корреляциями)
        base_price_per_meter = 250000  # базовая цена за м²
        
        # Коэффициенты
        metro_coeff = 1.0 + (30 - distance_to_metro_minutes) * 0.008
        repair_coeff = {
            "без отделки": 0.85, 
            "косметический": 1.0, 
            "евроремонт": 1.15, 
            "дизайнерский": 1.35
        }
        building_coeff = {
            "кирпичный": 1.10, 
            "монолитный": 1.15, 
            "панельный": 0.90, 
            "блочный": 0.95
        }
        
        floor_coeff = 1.0
        if floor == 1:
            floor_coeff = 0.92
        elif floor == total_floors:
            floor_coeff = 0.95
        elif 3 <= floor <= total_floors - 2:
            floor_coeff = 1.05
        
        district_coeff = np.random.uniform(0.85, 1.25)
        
        price_per_meter = (
            base_price_per_meter 
            * metro_coeff 
            * repair_coeff[repair_type]
            * building_coeff[building_type]
            * floor_coeff
            * district_coeff
        )
        
        # Добавляем шум
        price_per_meter *= np.random.uniform(0.92, 1.08)
        
        price = total_area * price_per_meter
        price = round(price / 10000) * 10000  # Округление до 10к
        
        data.append({
            "price": int(price),
            "total_area": round(total_area, 1),
            "living_area": round(living_area, 1),
            "kitchen_area": round(kitchen_area, 1),
            "rooms": int(rooms),
            "floor": int(floor),
            "total_floors": int(total_floors),
            "distance_to_metro_minutes": round(distance_to_metro_minutes, 1),
            "has_balcony": has_balcony,
            "repair_type": repair_type,
            "building_type": building_type,
            "geo_lat": round(geo_lat, 6),
            "geo_lon": round(geo_lon, 6),
        })
    
    return pd.DataFrame(data)


async def parse_cian_page(page_number: int) -> list[dict]:
    """
    Парсит одну страницу объявлений с Циан.
    
    Args:
        page_number: Номер страницы для парсинга
        
    Returns:
        Список словарей с данными квартир
    """
    try:
        import httpx
        from bs4 import BeautifulSoup
        
        url = f"https://www.cian.ru/cat.php?deal_type=sale&offer_type=flat&engine_version=2&p={page_number}"
        
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7",
        }
        
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(url, headers=headers)
            response.raise_for_status()
            
        soup = BeautifulSoup(response.text, "html.parser")
        
        # Поиск карточек объявлений
        cards = soup.find_all("div", {"data-name": "OffersSerpItem"})
        
        apartments = []
        for card in cards:
            try:
                # Извлечение цены
                price_elem = card.find("span", {"data-name": "Price"})
                if not price_elem:
                    continue
                price_text = price_elem.text.replace(" ", "").replace("₽", "").replace("\n", "")
                price = int("".join(filter(str.isdigit, price_text)))
                
                # Извлечение характеристик
                description = card.find("div", {"data-name": "Description"})
                if not description:
                    continue
                
                text = description.text
                
                # Парсинг комнат и площади
                rooms = 0
                total_area = 0.0
                
                if "комн." in text:
                    rooms_part = text.split("комн.")[0].strip().split()[-1]
                    rooms = int(rooms_part) if rooms_part.isdigit() else 0
                
                # Упрощенный парсинг площади
                apartments.append({
                    "price": price,
                    "total_area": total_area,
                    "living_area": 0.0,
                    "kitchen_area": 0.0,
                    "rooms": rooms,
                    "floor": 0,
                    "total_floors": 0,
                    "distance_to_metro_minutes": 15.0,
                    "has_balcony": True,
                    "repair_type": "косметический",
                    "building_type": "панельный",
                    "geo_lat": 55.75,
                    "geo_lon": 37.62,
                })
                
            except Exception as e:
                print(f"Ошибка парсинга карточки: {e}")
                continue
        
        return apartments
        
    except Exception as e:
        print(f"Ошибка парсинга страницы {page_number}: {e}")
        return []


async def parse_cian_all_pages(max_pages: int = 5) -> pd.DataFrame:
    """
    Парсит несколько страниц с Циан.
    
    Args:
        max_pages: Максимальное количество страниц для парсинга
        
    Returns:
        DataFrame с данными квартир
    """
    all_apartments = []
    
    for page in range(1, max_pages + 1):
        print(f"Парсинг страницы {page}/{max_pages}...")
        apartments = await parse_cian_page(page)
        all_apartments.extend(apartments)
        
        # Задержка между запросами
        await asyncio.sleep(2)
    
    return pd.DataFrame(all_apartments)


def save_mock_data(output_path: Optional[Path] = None) -> Path:
    """
    Генерирует и сохраняет моковые данные.
    
    Args:
        output_path: Путь для сохранения файла
        
    Returns:
        Путь к сохраненному файлу
    """
    if output_path is None:
        output_path = DATA_RAW_DIR / "mock_data.csv"
    
    print("Генерация моковых данных...")
    df = generate_mock_cian_data(n_samples=2000)
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Моковые данные сохранены в {output_path}")
    print(f"Размер датасета: {len(df)} записей")
    
    return output_path


if __name__ == "__main__":
    # По умолчанию генерируем моковые данные
    save_mock_data()
    
    # Раскомментируйте для запуска парсинга
    # asyncio.run(parse_cian_all_pages(max_pages=3))