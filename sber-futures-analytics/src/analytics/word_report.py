import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from typing import Tuple

def build_channel_chart(data, out_path, title):
    """
    Строит график цены с каналами и ATR, сохраняет в файл png.
    
    Принимает уже подготовленную таблицу с колонками: 
    close, middle, upper, lower, atr, begin. 
    Годится и для полного периода, и для среза за 30 дней.
    """
    # 1. Создаем фигуру и две оси (графика)
    fig, axes = plt.subplots(
        2, 1, 
        figsize=(14, 8), 
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]}
    )
    
    # 2. Верхний график: Цена и каналы
    ax = axes[0]
    ax.plot(data["begin"], data["close"], linewidth=1.0, color="black", label="Цена закрытия")
    ax.plot(data["begin"], data["middle"], linewidth=1.0, color="blue", label="Средняя линия")
    ax.plot(data["begin"], data["upper"], linewidth=0.9, color="red", label="Верхняя граница")
    ax.plot(data["begin"], data["lower"], linewidth=0.9, color="green", label="Нижняя граница")
    ax.fill_between(data["begin"], data["lower"], data["upper"], color="gray", alpha=0.12)
    
    ax.set_title(title)
    ax.set_ylabel("Цена, пункты")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    
    # 3. Нижний график: ATR
    ax2 = axes[1]
    ax2.plot(data["begin"], data["atr"], linewidth=1.0, color="purple", label="ATR")
    
    ax2.set_ylabel("ATR")
    ax2.set_xlabel("Дата")
    ax2.legend(loc="upper left", fontsize=8)
    ax2.grid(alpha=0.3)
    
    # 4. Форматирование дат на оси X (чтобы они не наезжали друг на друга)
    fig.autofmt_xdate()
    
    # 5. Сохранение и очистка памяти
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    
    return out_path

from typing import Tuple

# Предполагается, что функция build_channel_chart импортирована или определена выше

def build_both_charts(data: pd.DataFrame, date_label: str) -> Tuple[str, str]:
    """
    Строит два графика: за весь период и за последние 30 торговых дней.
    Возвращает пути к обеим картинкам.
    
    Параметры:
    - data: таблица, уже прошедшая через compute_channels 
            (с колонками middle, upper, lower, atr).
    - date_label: строка с датой (например, "2024-01-31") для именования файлов.
    """
    # 1. Для графиков берём строки, где канал уже посчитан, без пустых значений в начале.
    ready = data.dropna(subset=["middle", "upper", "lower", "atr"]).reset_index(drop=True)
    
    # 2. Строим график за весь период (используем f-строки)
    full_path = f"data/chart_full_{date_label}.png"
    build_channel_chart(
        data=ready,
        out_path=full_path,
        title="SBER непрерывный фьючерс, весь период",
    )
    
    # 3. Последние 30 торговых дней — это просто последние 30 строк подготовленных данных.
    last30 = ready.iloc[-30:]
    recent_path = f"data/chart_30d_{date_label}.png"
    
    build_channel_chart(
        data=last30,
        out_path=recent_path,
        title="SBER непрерывный фьючерс, последние 30 торговых дней",
    )
    
    return full_path, recent_path
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from typing import Dict


def build_word_report(
    facts: Dict[str, str],
    report_text: str,
    full_chart: str,
    recent_chart: str,
    out_path: str,
) -> str:
    """
    Собирает аналитическую записку в формате Word.
    
    Параметры:
    - facts: словарь численных фактов.
    - report_text: текстовый разбор от модели.
    - full_chart: путь к картинке за весь период.
    - recent_chart: путь к картинке за последние 30 дней.
    - out_path: путь, куда сохранить .docx файл.
    """
    doc = Document()

    # 1. Шапка записки
    title = doc.add_heading("Аналитическая записка к открытию торгов", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle_run = subtitle.add_run(
        f"Фьючерс на акции Сбербанка | Дата данных: {facts['date']} "
        f"| Контракт: {facts['contract']}"
    )
    subtitle_run.bold = True
    subtitle_run.font.size = Pt(12)
    
    doc.add_paragraph()  # пустая строка-разделитель

    # 2. Таблица ключевых показателей
    doc.add_heading("Ключевые показатели дня", level=1)
    
    rows = [
        ("Цена закрытия", f"{facts['close']} пунктов"),
        ("Изменение за день", f"{facts['change_pts']} пт ({facts['change_pct']} %)"),
        ("Средняя линия канала", str(facts["middle"])),
        ("Верхняя граница", str(facts["upper"])),
        ("Нижняя граница", str(facts["lower"])),
        ("Положение цены", facts["position"]),
        ("Отклонение от центра", f"{facts['dist_from_mid_atr']} ATR"),
        ("Тренд", facts["trend"]),
        ("Текущий ATR", str(facts["atr"])),
        ("Средний ATR за период", str(facts["atr_avg"])),
        ("Волатильность", facts["vol_state"]),
        ("Объём к среднему", str(facts["vol_ratio"])),
        ("Дней вверх / вниз", f"{facts['up_days']} / {facts['down_days']}"),
    ]
    
    table = doc.add_table(rows=len(rows), cols=2)
    table.style = "Light Grid Accent 1"
    
    for i, (name, value) in enumerate(rows):
        cell_name = table.cell(i, 0)
        cell_value = table.cell(i, 1)
        
        # Используем add_run вместо .text, чтобы гарантированно получить runs[0]
        name_run = cell_name.paragraphs[0].add_run(name)
        name_run.bold = True
        cell_value.paragraphs[0].text = value

    doc.add_paragraph()  # пустая строка-разделитель

    # 3. Текст разбора от модели
    doc.add_heading("Аналитический разбор", level=1)
    for block in report_text.split("\n"):
        block = block.strip()
        if block:
            doc.add_paragraph(block)

    # 4. Графики
    doc.add_heading("График за весь период", level=1)
    doc.add_picture(full_chart, width=Inches(6.5))
    
    doc.add_heading("График за последние 30 торговых дней", level=1)
    doc.add_picture(recent_chart, width=Inches(6.5))

    # 5. Дисклеймер
    doc.add_paragraph()
    disc = doc.add_paragraph()
    disc_run = disc.add_run(
        "Материал носит информационно-аналитический характер и не является "
        "индивидуальной инвестиционной рекомендацией. Решение о сделке "
        "принимает трейдер."
    )
    disc_run.italic = True
    disc_run.font.size = Pt(9)

    # 6. Сохранение
    doc.save(out_path)
    return out_path