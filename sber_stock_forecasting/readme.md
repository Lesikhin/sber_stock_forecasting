<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/CatBoost-1.2.7-orange?style=for-the-badge&logo=catboost" alt="CatBoost">
  <img src="https://img.shields.io/badge/SHAP-0.44.1-green?style=for-the-badge" alt="SHAP">
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" alt="License">
  <img src="https://img.shields.io/badge/Status-Production_Ready-brightgreen?style=for-the-badge" alt="Status">
  <img src="https://img.shields.io/badge/Market-MOEX-red?style=for-the-badge" alt="MOEX">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/ML-Time_Series-blue?style=flat-square" alt="Time Series">
  <img src="https://img.shields.io/badge/Task-Classification-purple?style=flat-square" alt="Classification">
  <img src="https://img.shields.io/badge/Feature_Engineering-42_features-orange?style=flat-square" alt="Features">
  <img src="https://img.shields.io/badge/Validation-Walk_Forward-green?style=flat-square" alt="Validation">
  <img src="https://img.shields.io/badge/Interpretability-SHAP-red?style=flat-square" alt="SHAP">
</p>

---

# Прогнозирование акций Сбербанка (SBER) с учетом дивидендной политики и макроэкономических факторов

> **Machine learning pipeline** для предсказания направления движения акций ПАО Сбербанк на горизонтах **1 день** и **5 дней** с учетом дивидендных гэпов, календарной сезонности российского рынка и геополитических шоков.

---

## Техническое задание (ТЗ)

<table>
<tr>
<td width="50%">

### Цели проекта
- Разработать воспроизводимый ML-пайплайн для предсказания направления и доходности акций SBER
- Учесть специфику российского рынка: дивидендные гэпы, налоговые периоды, геополитику
- Обеспечить интерпретируемость модели через SHAP-анализ
- Построить бэктест с реальными транзакционными издержками

### Бизнес-метрики успеха
- **Directional Accuracy:** > 53% (1 день), > 55% (5 дней)
- **Sharpe Ratio:** > 1.0
- **Max Drawdown:** не более чем на 15% хуже бенчмарка

</td>
<td width="50%">

### Источники данных
- **Котировки:** MOEX ISS API (дневные свечи с 2018 года, пагинация по 500 строк)
- **Дивиденды:** Официальные данные Мосбиржи (8 событий 2017-2025)
- **Геополитика:** Ручная курация через LLM-промпт (14 событий 2022-2026)

### Технологический стек
- **Модель:** CatBoost Classifier 1.2.7
- **Валидация:** TimeSeriesSplit (5 фолдов, Walk-Forward)
- **Интерпретация:** SHAP 0.44.1
- **Визуализация:** matplotlib, seaborn
- **Язык:** Python 3.11

</td>
</tr>
</table>

---

## Архитектура проекта

<details>
<summary><b>Нажмите, чтобы развернуть структуру проекта</b></summary>
text ```
sber_stock_forecasting/
├── main.py # Точка входа, оркестрация пайплайна
├── requirements.txt # Фиксированные версии зависимостей
├── README.md # Документация проекта
├── .gitignore # Исключения для Git
│
├── src/ # Исходный код (модули)
│ ├── init.py
│ ├── data_loader.py # Загрузка данных (MOEX ISS с пагинацией)
│ ├── feature_engineer.py # Генерация признаков + удаление мультиколлинеарности
│ ├── model.py # Обучение CatBoost с Walk-Forward CV
│ ├── backtest.py # Симулятор торговли и вывод сигналов
│ └── analysis.py # Корреляционная матрица и SHAP-анализ
│
├── data/ # Данные
│ ├── raw/ # Сырые данные (котировки)
│ ├── processed/ # Обработанные датасеты
│ └── external/ # Внешние данные (geo_events.json)
│
├── models/ # Артефакты обученных моделей (.cbm)
├── reports/ # Отчеты, графики, метрики
├── notebooks/ # Jupyter notebooks для EDA
├── tests/ # Unit-тесты
├── prompts/ # Промпты для LLM (геополитика)
└── logs/ # Логи выполнения

### Пошаговая установка

```bash
# 1. Клонирование репозитория
git clone https://github.com/Lesikhin/sber_stock_forecasting.git
cd sber_stock_forecasting

# 2. Создание виртуального окружения
python -m venv venv

# 3. Активация (Windows)
venv\Scripts\activate

# 4. Активация (Linux/Mac)
source venv/bin/activate

# 5. Установка зависимостей
pip install -r requirements.txt

Запуск пайплайна
python main.py

Ограничения и направления развития
<details>
<summary><b>Текущие ограничения</b></summary>

Отрицательная доходность бэктеста: Модель требует дополнительной оптимизации гиперпараметров и feature engineering
Геополитические данные: Ручная курация ограничивает масштабируемость; необходим автоматический парсинг новостей
Транзакционные издержки: Упрощенная модель (0.05% комиссия, 0.1% проскальзывание); реальные издержки варьируются
Одна акция: Пайплайн протестирован только на SBER; генерализация на другие акции не проверена
Смещение тестового периода: Последние 20% данных могут не представлять все рыночные режимы
</details>

<details>
<summary><b>Направления развития</b></summary>

Оптимизация гиперпараметров: Optuna или GridSearchCV для параметров CatBoost
Взаимодействие признаков: Добавление interaction terms (например, volatility_x_div_yield)
Ансамблевые методы: Комбинация CatBoost с LSTM или Transformer моделями
Автоматический парсинг новостей: Интеграция NLP-пайплайна для геополитических данных в реальном времени
Валидация на множестве акций: Тестирование пайплайна на GAZP, LKOH, YNDX
Walk-forward оптимизация: Переобучение с расширяющимся окном
Управление рисками: Размер позиции на основе волатильности и Sharpe ratio
Продакшен-деплой: FastAPI обертка для инференса в реальном времени
</details>

Лицензия
<p align="center">
<img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" alt="MIT License">
</p>

MIT License. См. файл LICENSE для деталей.