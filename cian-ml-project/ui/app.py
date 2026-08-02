# filepath: ui/app.py
"""
Streamlit интерфейс для сервиса предсказания стоимости квартир.
Подключается к FastAPI API и отображает результаты с SHAP объяснениями.
"""
import json
import os
from typing import Any, Dict, List, Optional

import plotly.graph_objects as go
import requests
import streamlit as st

# ==================== Константы ====================

# URL API (по умолчанию из env или localhost)
DEFAULT_API_URL = "http://localhost:8000"
API_URL = os.getenv("API_URL", DEFAULT_API_URL)

# Заголовок приложения
APP_TITLE = "🏠 Cian Price Predictor"
APP_DESCRIPTION = (
    "Сервис предсказания стоимости квартир на основе данных с Циан. "
    "Использует модель CatBoost с интерпретацией через SHAP."
)

# Цветовая палитра
COLORS = {
    "primary": "#1f77b4",
    "positive": "#2ca02c",
    "negative": "#d62728",
    "neutral": "#7f7f7f",
    "background": "#f0f2f6",
}

# Пресеты квартир для быстрого тестирования
APARTMENT_PRESETS = {
    "🏢 Стандартная однушка": {
        "total_area": 38.0,
        "living_area": 20.0,
        "kitchen_area": 10.0,
        "rooms": 1,
        "floor": 5,
        "total_floors": 12,
        "distance_to_metro_minutes": 15.0,
        "has_balcony": True,
        "repair_type": "косметический",
        "building_type": "панельный",
        "geo_lat": 55.75,
        "geo_lon": 37.62,
    },
    "🏡 Просторная трёшка": {
        "total_area": 85.0,
        "living_area": 52.0,
        "kitchen_area": 14.0,
        "rooms": 3,
        "floor": 7,
        "total_floors": 17,
        "distance_to_metro_minutes": 8.0,
        "has_balcony": True,
        "repair_type": "евроремонт",
        "building_type": "монолитный",
        "geo_lat": 55.75,
        "geo_lon": 37.62,
    },
    "✨ Премиум с дизайнерским ремонтом": {
        "total_area": 120.0,
        "living_area": 70.0,
        "kitchen_area": 20.0,
        "rooms": 4,
        "floor": 10,
        "total_floors": 22,
        "distance_to_metro_minutes": 5.0,
        "has_balcony": True,
        "repair_type": "дизайнерский",
        "building_type": "кирпичный",
        "geo_lat": 55.76,
        "geo_lon": 37.61,
    },
    "🔨 Без отделки (новостройка)": {
        "total_area": 55.0,
        "living_area": 30.0,
        "kitchen_area": 12.0,
        "rooms": 2,
        "floor": 3,
        "total_floors": 25,
        "distance_to_metro_minutes": 12.0,
        "has_balcony": False,
        "repair_type": "без отделки",
        "building_type": "монолитный",
        "geo_lat": 55.70,
        "geo_lon": 37.70,
    },
}


# ==================== Настройка страницы ====================

def configure_page() -> None:
    """Настраивает параметры страницы Streamlit."""
    st.set_page_config(
        page_title="Cian Price Predictor",
        page_icon="🏠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    
    # Кастомный CSS
    st.markdown(
        """
        <style>
        .main-header {
            font-size: 2.5rem;
            font-weight: 700;
            color: #1f77b4;
            margin-bottom: 0.5rem;
        }
        .sub-header {
            font-size: 1.1rem;
            color: #666;
            margin-bottom: 2rem;
        }
        .price-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 2rem;
            border-radius: 15px;
            color: white;
            text-align: center;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        }
        .price-value {
            font-size: 3rem;
            font-weight: 700;
            margin: 0.5rem 0;
        }
        .price-range {
            font-size: 1.2rem;
            opacity: 0.9;
        }
        .metric-card {
            background: white;
            padding: 1rem;
            border-radius: 10px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.05);
            border-left: 4px solid #1f77b4;
        }
        .factor-positive {
            color: #2ca02c;
            font-weight: 600;
        }
        .factor-negative {
            color: #d62728;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==================== API клиент ====================

def check_api_health() -> bool:
    """
    Проверяет доступность API.
    
    Returns:
        True если API доступен, False иначе
    """
    try:
        response = requests.get(f"{API_URL}/health", timeout=3)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def call_predict_api(apartment_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Вызывает API предсказания цены.
    
    Args:
        apartment_data: Словарь с параметрами квартиры
        
    Returns:
        Словарь с ответом API или None в случае ошибки
    """
    try:
        response = requests.post(
            f"{API_URL}/predict",
            json=apartment_data,
            timeout=10,
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.HTTPError as e:
        st.error(f"❌ Ошибка API: {e.response.status_code} - {e.response.text}")
        return None
    except requests.exceptions.ConnectionError:
        st.error(
            f"❌ Не удалось подключиться к API по адресу `{API_URL}`. "
            "Убедитесь, что FastAPI сервер запущен."
        )
        return None
    except requests.exceptions.Timeout:
        st.error("❌ Превышено время ожидания ответа от API")
        return None
    except Exception as e:
        st.error(f"❌ Неожиданная ошибка: {e}")
        return None


def get_model_info() -> Optional[Dict[str, Any]]:
    """Получает информацию о модели из API."""
    try:
        response = requests.get(f"{API_URL}/model-info", timeout=3)
        response.raise_for_status()
        return response.json()
    except Exception:
        return None


# ==================== Компоненты UI ====================

def render_sidebar() -> Dict[str, Any]:
    """
    Рендерит сайдбар с формой ввода параметров квартиры.
    
    Returns:
        Словарь с параметрами квартиры
    """
    with st.sidebar:
        st.header("⚙️ Параметры квартиры")
        
        # Пресеты
        st.subheader("🎯 Быстрый выбор")
        preset_names = list(APARTMENT_PRESETS.keys())
        selected_preset = st.selectbox(
            "Выберите пример квартиры:",
            ["Свои параметры"] + preset_names,
            index=0,
        )
        
        # Инициализируем значения из пресета или дефолты
        if selected_preset != "Свои параметры":
            preset_values = APARTMENT_PRESETS[selected_preset]
        else:
            preset_values = {}
        
        st.markdown("---")
        
        # Площадь
        st.subheader("📐 Площадь")
        total_area = st.slider(
            "Общая площадь, м²",
            min_value=15,
            max_value=300,
            value=int(preset_values.get("total_area", 55)),
            step=1,
        )
        living_area = st.slider(
            "Жилая площадь, м²",
            min_value=10,
            max_value=int(total_area * 0.9),
            value=int(preset_values.get("living_area", total_area * 0.6)),
            step=1,
        )
        kitchen_area = st.slider(
            "Площадь кухни, м²",
            min_value=3,
            max_value=min(50, int(total_area * 0.4)),
            value=int(preset_values.get("kitchen_area", total_area * 0.15)),
            step=1,
        )
        
        st.markdown("---")
        
        # Комнаты и этаж
        st.subheader("🏢 Комнаты и этаж")
        rooms = st.selectbox(
            "Количество комнат:",
            [1, 2, 3, 4, 5],
            index=preset_values.get("rooms", 2) - 1,
        )
        
        total_floors = st.selectbox(
            "Этажей в доме:",
            [5, 9, 12, 16, 17, 22, 25],
            index=[5, 9, 12, 16, 17, 22, 25].index(
                preset_values.get("total_floors", 12)
            ),
        )
        floor = st.slider(
            "Этаж квартиры:",
            min_value=1,
            max_value=total_floors,
            value=preset_values.get("floor", min(5, total_floors)),
            step=1,
        )
        
        st.markdown("---")
        
        # Локация
        st.subheader("📍 Локация")
        distance_to_metro = st.slider(
            "До метро, минут:",
            min_value=1,
            max_value=60,
            value=int(preset_values.get("distance_to_metro_minutes", 10)),
            step=1,
        )
        
        st.markdown("---")
        
        # Характеристики
        st.subheader("✨ Характеристики")
        has_balcony = st.checkbox(
            "Балкон",
            value=preset_values.get("has_balcony", True),
        )
        repair_type = st.selectbox(
            "Тип ремонта:",
            ["без отделки", "косметический", "евроремонт", "дизайнерский"],
            index=["без отделки", "косметический", "евроремонт", "дизайнерский"].index(
                preset_values.get("repair_type", "косметический")
            ),
        )
        building_type = st.selectbox(
            "Тип здания:",
            ["кирпичный", "монолитный", "панельный", "блочный"],
            index=["кирпичный", "монолитный", "панельный", "блочный"].index(
                preset_values.get("building_type", "панельный")
            ),
        )
        
        st.markdown("---")
        
        # Настройки API
        with st.expander("🔧 Настройки подключения"):
            global API_URL
            custom_api_url = st.text_input(
                "API URL:",
                value=API_URL,
                help="Адрес FastAPI сервера",
            )
            if custom_api_url != API_URL:
                API_URL = custom_api_url
                st.experimental_rerun()
        
        # Собираем данные
        apartment_data = {
            "total_area": float(total_area),
            "living_area": float(living_area),
            "kitchen_area": float(kitchen_area),
            "rooms": int(rooms),
            "floor": int(floor),
            "total_floors": int(total_floors),
            "distance_to_metro_minutes": float(distance_to_metro),
            "has_balcony": bool(has_balcony),
            "repair_type": repair_type,
            "building_type": building_type,
            "geo_lat": preset_values.get("geo_lat", 55.75),
            "geo_lon": preset_values.get("geo_lon", 37.62),
        }
        
        return apartment_data


def render_price_card(result: Dict[str, Any]) -> None:
    """
    Рендерит карточку с предсказанной ценой.
    
    Args:
        result: Результат предсказания из API
    """
    predicted_price = result["predicted_price"]
    confidence_interval = result["confidence_interval"]
    mae = result["mae"]
    
    # Форматирование цены
    price_formatted = f"{int(predicted_price):,}".replace(",", " ")
    min_price = f"{int(confidence_interval[0]):,}".replace(",", " ")
    max_price = f"{int(confidence_interval[1]):,}".replace(",", " ")
    
    st.markdown(
        f"""
        <div class="price-card">
            <div style="font-size: 1.2rem; opacity: 0.9;">💰 Предсказанная стоимость</div>
            <div class="price-value">{price_formatted} ₽</div>
            <div class="price-range">
                Диапазон: {min_price} — {max_price} ₽
            </div>
            <div style="font-size: 0.9rem; opacity: 0.8; margin-top: 0.5rem;">
                Средняя ошибка модели (MAE): {mae:,.0f} ₽
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_shap_explanation(result: Dict[str, Any]) -> None:
    """
    Рендерит SHAP объяснение предсказания.
    
    Args:
        result: Результат предсказания из API
    """
    if "shap_explanation" not in result:
        st.warning("SHAP объяснение недоступно")
        return
    
    shap_data = result["shap_explanation"]
    
    st.subheader("🔍 Почему именно такая цена?")
    
    # Текстовое объяснение
    explanation_text = shap_data.get("explanation_text", "")
    if explanation_text:
        st.info(f"💡 {explanation_text}")
    
    # Топ факторы в две колонки
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 📈 Факторы, увеличивающие цену")
        positive_factors = shap_data.get("positive_factors", [])
        if positive_factors:
            for factor in positive_factors[:3]:
                impact_mln = factor["impact"] / 1_000_000
                st.markdown(
                    f"<div class='factor-positive'>✅ "
                    f"<b>{factor['feature']}</b> = {factor['value']} "
                    f"(+{impact_mln:.2f} млн ₽)</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("Нет факторов, значительно увеличивающих цену")
    
    with col2:
        st.markdown("#### 📉 Факторы, уменьшающие цену")
        negative_factors = shap_data.get("negative_factors", [])
        if negative_factors:
            for factor in negative_factors[:3]:
                impact_mln = abs(factor["impact"]) / 1_000_000
                st.markdown(
                    f"<div class='factor-negative'>⚠️ "
                    f"<b>{factor['feature']}</b> = {factor['value']} "
                    f"(-{impact_mln:.2f} млн ₽)</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("Нет факторов, значительно уменьшающих цену")
    
    st.markdown("---")
    
    # SHAP Bar Chart
    st.markdown("#### 📊 Вклад каждого признака (SHAP values)")
    
    top_features = shap_data.get("top_features", [])
    if top_features:
        fig = create_shap_bar_chart(top_features)
        st.plotly_chart(fig, use_container_width=True)


def create_shap_bar_chart(features: List[Dict[str, Any]]) -> go.Figure:
    """
    Создает Plotly bar chart для SHAP значений.
    
    Args:
        features: Список фич с их вкладами
        
    Returns:
        Plotly Figure
    """
    # Сортируем по влиянию
    sorted_features = sorted(features, key=lambda x: abs(x["impact"]), reverse=True)
    
    feature_names = [f["feature"] for f in sorted_features]
    impacts = [f["impact"] / 1_000_000 for f in sorted_features]  # В млн ₽
    
    # Цвета: зеленый для положительных, красный для отрицательных
    colors = [
        COLORS["positive"] if imp > 0 else COLORS["negative"]
        for imp in impacts
    ]
    
    fig = go.Figure(
        data=[
            go.Bar(
                x=impacts,
                y=feature_names,
                orientation="h",
                marker_color=colors,
                text=[f"{imp:+.2f} млн" for imp in impacts],
                textposition="outside",
            )
        ]
    )
    
    fig.update_layout(
        title="Вклад признаков в предсказание цены",
        xaxis_title="Влияние на цену, млн ₽",
        yaxis_title="Признак",
        height=max(400, len(features) * 50),
        margin=dict(l=20, r=100, t=50, b=20),
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.2)")
    fig.update_yaxes(showgrid=False)
    
    return fig


def render_model_info() -> None:
    """Рендерит информацию о модели в сайдбаре."""
    model_info = get_model_info()
    
    if model_info:
        st.sidebar.markdown("---")
        st.sidebar.subheader("📊 Информация о модели")
        
        metrics = model_info.get("metrics", {})
        test_metrics = metrics.get("test_metrics", {})
        
        col1, col2 = st.sidebar.columns(2)
        
        with col1:
            st.metric("MAE", f"{test_metrics.get('mae', 0):,.0f} ₽")
        with col2:
            st.metric("R²", f"{test_metrics.get('r2', 0):.3f}")
        
        col3, col4 = st.sidebar.columns(2)
        
        with col3:
            st.metric("RMSE", f"{test_metrics.get('rmse', 0):,.0f} ₽")
        with col4:
            st.metric("MAPE", f"{test_metrics.get('mape', 0):.1f}%")
        
        st.sidebar.caption(
            f"Модель: {model_info.get('model_type', 'N/A')} "
            f"(итерация {model_info.get('best_iteration', 'N/A')})"
        )


def render_header() -> None:
    """Рендерит заголовок приложения."""
    st.markdown(
        f'<div class="main-header">{APP_TITLE}</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="sub-header">{APP_DESCRIPTION}</div>',
        unsafe_allow_html=True,
    )


def render_api_status() -> None:
    """Рендерит статус подключения к API."""
    is_healthy = check_api_health()
    
    if is_healthy:
        st.success("✅ API подключен и готов к работе")
    else:
        st.error(
            f"❌ API недоступен по адресу `{API_URL}`. "
            "Запустите FastAPI сервер: `python src/api/main.py`"
        )
        st.info(
            "💡 **Как запустить:**\n\n"
            "1. Установите зависимости: `pip install -r requirements.txt`\n\n"
            "2. Сгенерируйте данные: `python src/data/make_dataset.py`\n\n"
            "3. Предобработайте данные: `python src/data/preprocess.py`\n\n"
            "4. Обучите модель: `python src/models/train.py`\n\n"
            "5. Запустите API: `python src/api/main.py`\n\n"
            "6. Запустите UI (в другом терминале): `streamlit run ui/app.py`"
        )
        st.stop()


# ==================== Main ====================

def main() -> None:
    """Главная функция приложения."""
    configure_page()
    render_header()
    render_api_status()
    
    # Сайдбар с формой ввода
    apartment_data = render_sidebar()
    
    # Информация о модели
    render_model_info()
    
    # Основная область
    st.markdown("---")
    
    # Кнопка предсказания
    predict_clicked = st.button(
        "🎯 Предсказать цену",
        type="primary",
        use_container_width=True,
    )
    
    if predict_clicked:
        with st.spinner("🤖 Модель анализирует параметры квартиры..."):
            result = call_predict_api(apartment_data)
        
        if result:
            st.markdown("---")
            
            # Карточка с ценой
            render_price_card(result)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # SHAP объяснение
            render_shap_explanation(result)
            
            # Детали запроса
            with st.expander("📋 Детали запроса"):
                st.json(
                    {
                        "input": apartment_data,
                        "output": result,
                    }
                )
    else:
        # Приветственный экран
        st.markdown("### 👋 Начните работу")
        st.markdown(
            """
            **Как пользоваться:**
            
            1. 📝 Настройте параметры квартиры в боковой панели слева
            2. 🎯 Или выберите готовый пример из выпадающего списка
            3. 💰 Нажмите кнопку **"Предсказать цену"**
            4. 🔍 Изучите SHAP объяснение, чтобы понять, какие факторы повлияли на цену
            
            **Особенности сервиса:**
            
            - 🧠 Модель CatBoost обучена на реалистичных данных
            - 📊 SHAP значения показывают вклад каждого признака
            - 🎯 Доверительный интервал учитывает ошибку модели (MAE)
            - ⚡ Быстрый инференс через FastAPI
            """
        )
        
        # Примеры квартир
        st.markdown("### 🎯 Попробуйте готовые примеры")
        cols = st.columns(len(APARTMENT_PRESETS))
        
        for idx, (name, preset) in enumerate(APARTMENT_PRESETS.items()):
            with cols[idx]:
                st.markdown(f"**{name}**")
                st.caption(
                    f"📐 {preset['total_area']} м² • "
                    f"🛏 {preset['rooms']} комн. • "
                    f"🚇 {preset['distance_to_metro_minutes']} мин"
                )
                if st.button("Выбрать", key=f"preset_{idx}"):
                    st.session_state["selected_preset"] = name
                    st.experimental_rerun()


if __name__ == "__main__":
    main()