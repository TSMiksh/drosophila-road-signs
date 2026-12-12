import json
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Inches, Pt, RGBColor
from pptx import Presentation
from pptx.dml.color import RGBColor as PptxRGB
from pptx.util import Inches as PptxInches
from pptx.util import Pt as PptxPt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
FORMULAS_DIR = ROOT / "results" / "_formulas"
DOCS.mkdir(parents=True, exist_ok=True)
FORMULAS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["font.family"] = "STIXGeneral"

Segment = Tuple[str, Optional[str]]  # (text, None | "sub" | "sup" | "bold")


def _add_body(doc: Document, text: str, indent: bool = True, bold: bool = False) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    if indent:
        pf.first_line_indent = Cm(1.25)
    pf.line_spacing = 1.08
    pf.space_after = Pt(8)
    pf.space_before = Pt(0)
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(14)
    run.font.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)


def _add_rich_body(doc: Document, segments: List[Segment], indent: bool = True) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    if indent:
        pf.first_line_indent = Cm(1.25)
    pf.line_spacing = 1.08
    pf.space_after = Pt(8)
    pf.space_before = Pt(0)
    for text, style in segments:
        run = p.add_run(text)
        run.font.name = "Times New Roman"
        run.font.size = Pt(14)
        run.font.color.rgb = RGBColor(0, 0, 0)
        if style == "sub":
            run.font.subscript = True
        elif style == "sup":
            run.font.superscript = True
        elif style == "bold":
            run.font.bold = True


def _add_heading_centered(doc: Document, text: str, space_before: int = 12) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(8)
    pf.keep_with_next = True
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(14)
    run.font.bold = True
    run.font.color.rgb = RGBColor(0, 0, 0)


def _add_bullet(doc: Document, lead: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.line_spacing = 1.08
    pf.space_after = Pt(4)
    r1 = p.add_run(lead)
    r1.font.name = "Times New Roman"
    r1.font.size = Pt(14)
    r1.font.bold = True
    r1.font.color.rgb = RGBColor(0, 0, 0)
    r2 = p.add_run(text)
    r2.font.name = "Times New Roman"
    r2.font.size = Pt(14)
    r2.font.color.rgb = RGBColor(0, 0, 0)


def _add_omml_xml(doc: Document, inner_omml: str) -> None:
    """Вставляет нативное векторное уравнение Word/Google Docs (OMML, Cambria Math 14 pt)."""
    from docx.oxml import parse_xml

    omml = (
        '<m:oMathPara xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" '
        'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<m:oMath>{inner_omml}</m:oMath>"
        "</m:oMathPara>"
    )
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(8)
    p._p.append(parse_xml(omml))


def _m_r(text: str) -> str:
    return (
        "<m:r>"
        '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/><w:sz w:val="28"/></w:rPr>'
        f"<m:t>{text}</m:t>"
        "</m:r>"
    )


def _m_sub(base: str, sub: str) -> str:
    return f"<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>"


def _m_sup(base: str, sup: str) -> str:
    return f"<m:sSup><m:e>{base}</m:e><m:sup>{sup}</m:sup></m:sSup>"


def _m_subsup(base: str, sub: str, sup: str) -> str:
    return f"<m:sSubSup><m:e>{base}</m:e><m:sub>{sub}</m:sub><m:sup>{sup}</m:sup></m:sSubSup>"


def _m_frac(num: str, den: str) -> str:
    return f"<m:f><m:num>{num}</m:num><m:den>{den}</m:den></m:f>"


def _m_sum(sub: str, sup: str, expr: str) -> str:
    return (
        "<m:nary>"
        '<m:naryPr><m:chr m:val="∑"/></m:naryPr>'
        f"<m:sub>{sub}</m:sub><m:sup>{sup}</m:sup><m:e>{expr}</m:e>"
        "</m:nary>"
    )


def _add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 5.6) -> None:
    if not img_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(4)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(10)
    r = p_cap.add_run(caption)
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    r.font.italic = True
    r.font.color.rgb = RGBColor(0, 0, 0)


def build_docx(metrics: dict, ablation: dict, connectome: dict) -> Path:
    doc = Document()

    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.0)
    sec.bottom_margin = Cm(2.0)
    sec.left_margin = Cm(3.0)
    sec.right_margin = Cm(1.5)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(14)
    normal.font.color.rgb = RGBColor(0, 0, 0)

    # ================= ТИТУЛЬНЫЙ ЛИСТ =================
    title_lines = [
        ("Министерство Образования Республики Беларусь", False),
        ("Государственное учреждение образования", False),
        ("БЕЛОРУССКИЙ ГОСУДАРСТВЕННЫЙ УНИВЕРСИТЕТ ИНФОРМАТИКИ И РАДИОЭЛЕКТРОНИКИ", True),
        ("Факультет информационных технологий и управления", False),
        ("Кафедра систем управления", False),
    ]
    for line, is_bold in title_lines:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(line)
        r.font.name = "Times New Roman"
        r.font.size = Pt(14)
        r.font.bold = is_bold

    for _ in range(4):
        doc.add_paragraph()

    mid_lines = [
        ("Дисциплина: «Основы машинного обучения»", False),
        ("Пояснительная записка к проекту", True),
        ("На тему:", False),
        ("«Классификация дорожных знаков на основе биоинспирированной модели мозга плодовой мухи Drosophila melanogaster»", True),
    ]
    for line, is_bold in mid_lines:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(8)
        r = p.add_run(line)
        r.font.name = "Times New Roman"
        r.font.size = Pt(14)
        r.font.bold = is_bold

    for _ in range(5):
        doc.add_paragraph()

    for line in ["Выполнили:", "Ст. гр. 420603", "Микша В.А.", "Василевский В.В.", "Рында Р.Д."]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(line)
        r.font.name = "Times New Roman"
        r.font.size = Pt(14)

    for _ in range(3):
        doc.add_paragraph()

    p_city = doc.add_paragraph()
    p_city.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_city = p_city.add_run("Минск 2026")
    r_city.font.name = "Times New Roman"
    r_city.font.size = Pt(14)

    doc.add_page_break()

    # ================= ВВЕДЕНИЕ =================
    _add_heading_centered(doc, "ВВЕДЕНИЕ", space_before=0)
    _add_body(
        doc,
        "Задача распознавания дорожных знаков является одной из ключевых прикладных проблем компьютерного зрения в системах помощи водителю (ADAS) и автономного транспорта. "
        "Традиционно для её решения применяются глубокие свёрточные нейронные сети (CNN), требующие обучения миллионов параметров методом обратного распространения ошибки. "
        "Однако биологические нервные системы решают задачи сенсорного распознавания принципиально иначе: за счёт разреженного случайного расширения признаков и локального латерального торможения.",
    )
    _add_body(
        doc,
        "Целью настоящего проекта является разработка, программная реализация и экспериментальная оценка системы многоклассовой классификации дорожных знаков (европейских и стандартов СНГ/РБ СТБ 1140-2013), "
        "в которой извлечение признаков выполняется биоинспирированной моделью зрительной доли и грибовидных тел плодовой мухи Drosophila melanogaster, а также резервуаром на базе реального коннектома (полной карты нейронов и синаптических связей мозга организма) FlyWire v783.",
    )
    _add_body(
        doc,
        "Для достижения поставленной цели разработан модульный программный комплекс на языке Python, включающий следующие основные компоненты:",
    )
    _add_bullet(doc, "src/dataset.py - ", "загрузка и групповое разбиение датасетов (GTSRB, RTSD СНГ, BelgiumTSC, пользовательская папка знаков РБ data/custom_rb);")
    _add_bullet(doc, "src/preprocessing.py - ", "модель фасеточного глаза (28×28 омматидиев), выделение цветовых каналов, ON/OFF-каналов ламины и ориентированных границ лобулы;")
    _add_bullet(doc, "src/fly_model.py - ", "модель грибовидных тел (Kenyon Cells с разреженной проекцией, строгое торможение APL k-WTA, спайковый режим LIF + Poisson и декодер TorchLinearMBON);")
    _add_bullet(doc, "src/connectome_model.py и src/eval_connectome.py - ", "спайковый резервуар на реальном коннектоме FlyWire v783 и контроль со знаковым degree-preserving переподключением;")
    _add_bullet(doc, "src/baseline.py - ", "классические бейзлайны (LogisticRegression на сырых пикселях и свёрточная сеть SimpleCNN с BatchNorm2d);")
    _add_bullet(doc, "src/train_eval.py и src/train_europe_cis.py - ", "пайплайны обучения, валидации с early stopping и визуализации результатов;")
    _add_bullet(doc, "src/ablation.py и finetune_rb.py - ", "абляционные эксперименты (устойчивость к шуму и подбор k-WTA на Validation) и дообучение под знаки РБ;")
    _add_bullet(doc, "dashboard.py и static/dashboard.html - ", "веб-панель мониторинга статуса обучения и интерактивного тестирования знаков.")

    # ================= ФОРМАЛЬНАЯ ПОСТАНОВКА ЗАДАЧИ =================
    _add_heading_centered(doc, "ФОРМАЛЬНАЯ ПОСТАНОВКА ЗАДАЧИ")
    _add_rich_body(
        doc,
        [
            ("Пусть задана обучающая выборка изображений дорожных знаков D = {(I", None),
            ("i", "sub"),
            (", y", None),
            ("i", "sub"),
            (")}", None),
            ("i=1..N", "sub"),
            (", где I", None),
            ("i", "sub"),
            (" - RGB-изображение знака, а y", None),
            ("i", "sub"),
            (" ∈ {0, 1, ..., C − 1} - метка класса (C = 10, 43 или 224 класса). "
             "Требуется построить отображение f: I → ŷ, разделённое на биологически мотивированный кодировщик признаков Φ(I) и обучаемый линейный считывающий слой MBON.", None),
        ],
    )
    _add_body(
        doc,
        "1. Предобработка сетчатки и зрительной доли (Optic Lobe). Изображение приводится к разрешению 28×28 (784 омматидия). Для яркости L = 0.299R + 0.587G + 0.114B вычисляется разность гауссиан (DoG), разделяемая на ON- и OFF-каналы ламины:",
    )
    _add_omml_xml(
        doc,
        _m_r("DoG(L) = G(L, ") + _m_sub(_m_r("σ"), _m_r("1")) + _m_r(") − G(L, ") + _m_sub(_m_r("σ"), _m_r("2")) + _m_r(")"),
    )
    _add_omml_xml(
        doc,
        _m_r("ON = max(0, DoG(L)),   OFF = max(0, −DoG(L))"),
    )
    _add_rich_body(
        doc,
        [
            ("Дополнительно вычисляются 4 карты ориентированных границ E", None),
            ("θ", "sub"),
            (" = |L * K", None),
            ("θ", "sub"),
            ("| (ядра Собеля 3×3 для углов 0°, 45°, 90°, 135°). Итоговый вектор признаков x ∈ ℝ", None),
            ("7056", "sup"),
            (" (28×28×9) подвергается L2-нормировке (gain control):", None),
        ],
    )
    _add_omml_xml(
        doc,
        _m_r("x̃ = ") + _m_frac(_m_r("x"), _m_sub(_m_r("‖x‖"), _m_r("2")) + _m_r(" + ε")),
    )

    _add_rich_body(
        doc,
        [
            ("2. Грибовидные тела (Kenyon Cells и торможение APL). Каждая из N", None),
            ("KC", "sub"),
            (" = 8000 клеток Кеньона получает k", None),
            ("in", "sub"),
            (" = 24 случайных возбуждающих связей от входа (матрица W", None),
            ("KC", "sub"),
            (" ∈ ℝ", None),
            ("7056×8000", "sup"),
            (", веса w", None),
            ("ij", "sub"),
            (" ~ U(0.5, 1.5)). В неспайковом режиме вычисляется h = x̃ W", None),
            ("KC", "sub"),
            (", после чего глобальное торможение APL оставляет строго k = ⌊p · N", None),
            ("KC", "sub"),
            ("⌋ наибольших активаций (k-WTA через argpartition, p = 0.05).", None),
        ],
    )
    _add_body(
        doc,
        "В спайковом режиме (LIF + Poisson) за T = 20 шагов входные спайки кодируются распределением Бернулли с вероятностью пропорциональной x̃ и интегрируются мембранным потенциалом клеток Кеньона:",
    )
    _add_omml_xml(
        doc,
        _m_r("v(t) = λ · v(t − 1) + ") + _m_sub(_m_r("s"), _m_r("in")) + _m_r("(t) · ") + _m_sub(_m_r("W"), _m_r("KC")) + _m_r(",   λ = 0.85"),
    )
    _add_omml_xml(
        doc,
        _m_r("z = ") + _m_frac(_m_r("1"), _m_r("T")) + _m_sum(_m_r("t = 1"), _m_r("T"), _m_sub(_m_r("s"), _m_r("KC")) + _m_r("(t)")),
    )
    _add_rich_body(
        doc,
        [
            ("На каждом шаге срабатывают не более k нейронов с наибольшим потенциалом выше порога v", None),
            ("th", "sub"),
            (" = 0.5, после чего их потенциал сбрасывается в 0. Выходным представлением стимула служит вектор средних частот спайков z ∈ ℝ", None),
            ("8000", "sup"),
            (".", None),
        ],
    )
    _add_body(
        doc,
        "3. Декодер MBON и функция потерь. Считывающий слой Mushroom Body Output Neurons (MBON) реализуется как линейный классификатор поверх стандартизированного вектора ẑ:",
    )
    _add_omml_xml(
        doc,
        _m_r("P(y = c | ẑ) = ")
        + _m_frac(
            _m_r("exp(") + _m_subsup(_m_r("w"), _m_r("c"), _m_r("T")) + _m_r("ẑ + ") + _m_sub(_m_r("b"), _m_r("c")) + _m_r(")"),
            _m_sum(_m_r("j = 0"), _m_r("C − 1"), _m_r("exp(") + _m_subsup(_m_r("w"), _m_r("j"), _m_r("T")) + _m_r("ẑ + ") + _m_sub(_m_r("b"), _m_r("j")) + _m_r(")")),
        ),
    )
    _add_omml_xml(
        doc,
        _m_r("L = −")
        + _m_sum(_m_r("i = 1"), _m_r("N"), _m_r("log P(") + _m_sub(_m_r("y"), _m_r("i")) + _m_r(" | ") + _m_sub(_m_r("ẑ"), _m_r("i")) + _m_r(")"))
        + _m_r(" + α") + _m_subsup(_m_r("‖W‖"), _m_r("2"), _m_r("2")),
    )
    _add_rich_body(
        doc,
        [
            ("Оптимизация весов {w", None),
            ("c", "sub"),
            (", b", None),
            ("c", "sub"),
            ("} выполняется минимизацией кросс-энтропии с L2-регуляризацией (AdamW, cosine annealing, early stopping по Validation) или L2-регуляризованной логистической регрессией. "
             "Качество оценивается по метрикам Accuracy и Macro F1-score (среднее F1 по всем классам, учитывающее дисбаланс выборки).", None),
        ],
    )

    # ================= ОПИСАНИЕ ПРОГРАММНЫХ МОДУЛЕЙ =================
    _add_heading_centered(doc, "ОПИСАНИЕ ПРОГРАММНЫХ МОДУЛЕЙ")
    modules_desc = [
        ("Модуль src/dataset.py", "Отвечает за загрузку GTSRB (10 или 43 класса), европейского BelgiumTSC (62 класса с извлечением track_id из имён файлов), датасета СНГ RTSD (119 классов с ≥40 примерами) и пользовательских фото РБ из data/custom_rb. Для RTSD, GTSRB и BelgiumTSC применяется групповое разбиение grouped_split_indices по идентификатору трека, что исключает утечку кадров одного физического знака."),
        ("Модуль src/preprocessing.py", "Класс OmmatidiaPreprocessor реализует адаптацию изображений к фасеточному зрению (билинейный ресайз до 28×28, вычисление DoG ON/OFF при σ₁=0.8, σ₂=2.0 и свёртку с 4 направленными ядрами 3×3)."),
        ("Модуль src/fly_model.py", "Содержит базовый интерфейс BaseFlyBrain, реализацию FlyMushroomBody (разреженная CSR-матрица W_KC, строгое k-WTA через argpartition, воспроизводимый спайковый LIF-режим, независимый от размера батча) и воспроизводимый декодер TorchLinearMBON."),
        ("Модуль src/connectome_model.py и src/eval_connectome.py", "Загружает реальный граф связей мозга дрозофилы FlyWire v783 (Connectivity_783.parquet), выделяет ядро из 12 000 нейронов с 1 749 080 возбуждающими и тормозными связями и сравнивает его с двумя контролями: знаковым Maslov-Sneppen rewiring с сохранением степеней и моделью без рекуррентных связей (no_recurrence=True)."),
        ("Модуль src/baseline.py", "Реализует два контрольных бейзлайна: LogisticRegression по сырым RGB-пикселям (2352 признака) и свёрточную нейросеть SimpleCNN (два свёрточных блока с BatchNorm2d, ReLU, MaxPool2d и полносвязным классификатором)."),
        ("Модули src/train_eval.py, src/train_europe_cis.py и src/ablation.py", "Выполняют обучение, подбор гиперпараметра разреженности k-WTA строго на Validation-выборке, оценку устойчивости к гауссову шуму (std от 0 до 0.30), сохранение конфигурации run_config.json и построение графиков."),
        ("Модули finetune_rb.py, dashboard.py и тесты", "finetune_rb.py обеспечивает дообучение MBON-слоя под знаки РБ с сохранением глобальных смещений классов (offsets) и безопасным разбиением малых классов (_safe_rb_split). dashboard.py поднимает веб-сервер (порт 8765) с метриками активной модели и живым инференсом. Корректность пайплайна покрыта 10 unit-тестами (tests/test_fly_pipeline.py) и GitHub Actions CI."),
    ]
    for title, desc in modules_desc:
        _add_bullet(doc, title + ". ", desc)

    # ================= РЕЗУЛЬТАТЫ =================
    _add_heading_centered(doc, "РЕЗУЛЬТАТЫ")

    raw_m = metrics.get("Raw Pixels (LogReg)", {})
    mb_m = metrics.get("Fly Brain (MB k-WTA)", {})
    snn_m = metrics.get("Fly Brain (Spiking LIF)", {})
    cnn_m = metrics.get("SimpleCNN (ref)", {})
    eu_m = metrics.get("Fly Brain Spiking (224 EU+CIS)", {})

    _add_body(
        doc,
        f"1. Эксперимент на подмножестве GTSRB (10 классов: 10 830 train / 5 280 test, единое разрешение 28×28). "
        f"Линейная регрессия по сырым пикселям показала Accuracy = {raw_m.get('accuracy', 0):.4f} (Macro F1 = {raw_m.get('macro_f1', 0):.4f}). "
        f"Неспайковая модель грибовидных тел (MB k-WTA, 8000 KC, sparsity = 5%) достигла Accuracy = {mb_m.get('accuracy', 0):.4f} (Macro F1 = {mb_m.get('macro_f1', 0):.4f}). "
        f"Спайковая версия Fly Brain (Spiking LIF + Poisson) превзошла все сравниваемые модели на данных условиях: Accuracy = {snn_m.get('accuracy', 0):.4f}, Macro F1 = {snn_m.get('macro_f1', 0):.4f}. "
        f"Контрольная свёрточная сеть SimpleCNN (12 эпох, BatchNorm2d) показала Accuracy = {cnn_m.get('accuracy', 0):.4f} (Macro F1 = {cnn_m.get('macro_f1', 0):.4f}).",
    )

    _add_figure(doc, RESULTS / "comparison.png", "Рисунок 1 - Сравнение точности (Accuracy) и Macro F1-score моделей на GTSRB (10 классов)")
    _add_figure(doc, RESULTS / "confusion_matrix.png", "Рисунок 2 - Матрица ошибок спайковой модели мозга дрозофилы (10 классов GTSRB)")
    _add_figure(doc, RESULTS / "kc_activations_tsne.png", "Рисунок 3 - t-SNE проекция разреженных активаций Kenyon Cells на тестовой выборке")

    best_sp = ablation.get("best_sparsity", 0.2)
    best_test = ablation.get("best_test_accuracy", 0.0)
    noise_snn = ablation.get("noise_curves", {}).get("Fly Brain (Spiking LIF)", [])
    n10 = noise_snn[2] if len(noise_snn) > 2 else 0.0

    _add_body(
        doc,
        f"2. Абляционные эксперименты и устойчивость к шуму (Validation-подбор). Подбор доли активных нейронов в k-WTA выполнялся на внутренней Validation-выборке (20% от train): "
        f"оптимум достигнут при sparsity = {best_sp:.2f}, что дало однократную итоговую точность на Test = {best_test:.4f}. "
        f"При добавлении гауссова шума std = 0.10 спайковая модель сохранила точность {n10:.4f} (против 0.9057 у сырых пикселей).",
    )
    _add_figure(doc, RESULTS / "ablation_study.png", "Рисунок 4 - Устойчивость к гауссову шуму и подбор разреженности APL (k-WTA) на Validation")

    fw_real = connectome.get("FlyWire v783 Connectome", {})
    fw_shuf = connectome.get("Shuffled Connectome", {})
    _add_body(
        doc,
        f"3. Тест реального коннектома FlyWire v783 (12 000 нейронов ядра, {fw_real.get('n_synapses', 0):,} связей: {fw_real.get('n_excitatory', 0):,} возбуждающих и {fw_real.get('n_inhibitory', 0):,} тормозных). "
        f"Реальный коннектом показал Accuracy = {fw_real.get('accuracy', 0):.4f} (Macro F1 = {fw_real.get('macro_f1', 0):.4f}) при низкой средней активности нейронов ({fw_real.get('active_pct', 0)}%). "
        f"Контрольный граф со знаковым degree-preserving переподключением показал Accuracy = {fw_shuf.get('accuracy', 0):.4f}, однако за счёт существенно более высокой и менее разреженной активности ({fw_shuf.get('active_pct', 0)}% активных нейронов). "
        f"Данный результат честно показывает, что случайное назначение входных нейронов по степени не моделирует анатомическую ретинотопию зрительной системы мухи.",
    )

    _add_body(
        doc,
        f"4. Масштабирование на объединённую базу Европа + СНГ (224 класса: 119 СНГ RTSD + 43 GTSRB + 62 BelgiumTSC; 34 772 train / 11 109 test, из них 215 классов представлены в Test, 9 редких классов BelgiumTSC отсутствуют в официальном архиве Testing). "
        f"При честном групповом разбиении RTSD по sign_id спайковая модель достигла общей точности {eu_m.get('accuracy', 0):.4f} (Macro F1 по всем 224 классам = {eu_m.get('macro_f1', 0):.4f}), "
        f"а на знаках стандарта СНГ/РБ - {eu_m.get('rtsd_accuracy', 0):.4f}. "
        f"Основной источник ошибок - визуально близкие знаки скоростных ограничений при низком разрешении 28×28 и отсутствие унификации дублирующихся семантических классов между тремя национальными стандартами.",
    )

    # ================= ЗАКЛЮЧЕНИЕ =================
    _add_heading_centered(doc, "ЗАКЛЮЧЕНИЕ")
    _add_body(
        doc,
        "В ходе выполнения проекта разработан и экспериментально проверен программный комплекс для классификации дорожных знаков на основе модели мозга плодовой мухи Drosophila melanogaster. "
        "Показано, что сочетание биологически мотивированной предобработки зрительной доли (ON/OFF-каналы ламины и ориентированные границы лобулы), разреженной проекции в Kenyon Cells со строгим k-WTA торможением и спайковой динамики LIF позволяет достигать точности 94.51% на 10 классах GTSRB и 76.32% на 119 классах СНГ без утечки видеопоследовательностей. "
        "Система поддерживает инкрементальное дообучение под фотографии знаков Республики Беларусь (finetune_rb.py) и интерактивный веб-мониторинг (dashboard.py).",
    )

    # ================= СПИСОК ИСТОЧНИКОВ =================
    _add_heading_centered(doc, "СПИСОК ИСПОЛЬЗОВАННЫХ ИСТОЧНИКОВ")
    sources = [
        "1. Shiu P. K. et al. A leaky integrate-and-fire computational model based on the connectome of the entire adult Drosophila brain reveals insights into sensorimotor processing // Nature. - 2024. - Vol. 634. - P. 210–219.",
        "2. Dasgupta S., Stevens C. F., Navlakha S. A neural algorithm for a fundamental computing problem // Science. - 2017. - Vol. 358, Issue 6364. - P. 793–796.",
        "3. Stallkamp J. et al. Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition // Neural Networks. - 2012. - Vol. 32. - P. 323–332 (GTSRB Dataset).",
        "4. Shakhuro V. I., Konushin A. S. Russian traffic sign images dataset (RTSD) // Computer Optics. - 2016. - Vol. 40, № 2. - P. 294–300.",
        "5. Timofte R., Zimmermann K., Van Gool L. Multi-view traffic sign detection, recognition, and 3D localisation // Machine Vision and Applications. - 2014 (BelgiumTSC Dataset).",
    ]
    for s in sources:
        _add_body(doc, s, indent=False)

    out_docx = DOCS / "ОМО_Пояснительная_записка_Дрозофила.docx"
    try:
        doc.save(str(out_docx))
    except PermissionError:
        out_docx = DOCS / "ОМО_Пояснительная_записка_Дрозофила_v2.docx"
        doc.save(str(out_docx))
    return out_docx


def build_pptx(metrics: dict, ablation: dict, connectome: dict) -> Path:
    prs = Presentation()
    prs.slide_width = PptxInches(13.333)
    prs.slide_height = PptxInches(7.5)
    blank_layout = prs.slide_layouts[6]

    BG = PptxRGB(15, 23, 42)
    ACCENT = PptxRGB(56, 189, 248)
    WHITE = PptxRGB(241, 245, 249)

    def _new_slide(title: str, subtitle: str = "", notes: str = ""):
        slide = prs.slides.add_slide(blank_layout)
        fill = slide.background.fill
        fill.solid()
        fill.fore_color.rgb = BG

        tb = slide.shapes.add_textbox(PptxInches(0.7), PptxInches(0.35), PptxInches(11.9), PptxInches(0.9))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = title
        r.font.size = PptxPt(28)
        r.font.bold = True
        r.font.color.rgb = WHITE

        if subtitle:
            p2 = tf.add_paragraph()
            r2 = p2.add_run()
            r2.text = subtitle
            r2.font.size = PptxPt(15)
            r2.font.color.rgb = ACCENT

        if notes:
            slide.notes_slide.notes_text_frame.text = notes
        return slide

    def _add_bullets(slide, items, left=0.7, top=1.45, width=11.8, height=5.4, size=18):
        tb = slide.shapes.add_textbox(PptxInches(left), PptxInches(top), PptxInches(width), PptxInches(height))
        tf = tb.text_frame
        tf.word_wrap = True
        for i, item in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = PptxPt(12)
            r = p.add_run()
            r.text = "• " + item
            r.font.size = PptxPt(size)
            r.font.color.rgb = WHITE

    s1 = _new_slide(
        "Классификация дорожных знаков моделью мозга плодовой мухи",
        "БГУИР • ФИТУ • Кафедра систем управления • Дисциплина «Основы машинного обучения»",
        notes="Представление темы, 30 секунд: почему мозг мухи и классификация дорожных знаков.",
    )
    _add_bullets(
        s1,
        [
            "Выполнили: ст. гр. 420603 Микша В.А., Василевский В.В., Рында Р.Д.",
            "Цель: построить многоклассовую систему распознавания дорожных знаков (Европа + СНГ/РБ) без глубоких свёрточных сетей, на базе зрительной доли и грибовидных тел Drosophila melanogaster.",
            "Репозиторий: github.com/TSMiksh/drosophila-road-signs",
        ],
        top=2.4,
        size=20,
    )

    s2 = _new_slide(
        "Архитектура: от фасеточного глаза к MBON",
        "Зрительная доля (Optic Lobe) → Грибовидные тела (Mushroom Body) → Декодер MBON",
        notes="1 минута: объяснить 28x28 омматидиев, ON/OFF ламину, 4 ориентации лобулы, 8000 KC с 5% k-WTA.",
    )
    _add_bullets(
        s2,
        [
            "Сетчатка (28×28 омматидиев): сохранение цвета RGB (критично для красных/синих знаков).",
            "Ламина (L1/L2): разность гауссиан (DoG) → разделение локального контраста на ON и OFF каналы.",
            "Лобула: 4 фильтра ориентированных границ (0°, 45°, 90°, 135°) → итого 7056 признаков.",
            "Грибовидные тела (Kenyon Cells): разреженная случайная проекция в 8000 нейронов (k_in = 24 связей на нейрон).",
            "Торможение APL (k-WTA) + LIF: за 20 шагов активны строго ≤5% нейронов (энергоэффективное разреженное кодирование).",
            "Считывающий слой MBON: линейный классификатор поверх частот спайков KC.",
        ],
        size=17,
    )

    s3 = _new_slide(
        "Математическая основа",
        "Почему случайная разреженная проекция + k-WTA разделяет классы",
        notes="1 минута: формула LIF, строгое k-WTA через argpartition, Cross-Entropy + L2.",
    )
    _add_bullets(
        s3,
        [
            "L2 gain control: x̃ = x / (||x||₂ + ε) - инвариантность к общей яркости кадра.",
            "Спайковая динамика LIF: v(t) = 0.85·v(t−1) + s_in(t)·W_KC, где s_in(t) ~ Bernoulli(0.5·x̃ / max(x̃)).",
            "Глобальное торможение APL: на каждом шаге спайкуют строго top-k (argpartition) нейронов выше порога v_th = 0.5.",
            "Декодер MBON: минимизация Cross-Entropy с L2-регуляризацией (AdamW / LogisticRegression).",
            "Оценка качества: Accuracy и Macro F1 (учёт дисбаланса редких знаков).",
        ],
        size=18,
    )

    s4 = _new_slide(
        "Данные: Европа + СНГ (224 класса) и защита от утечек",
        "RTSD (119 СНГ) + GTSRB (43 DE) + BelgiumTSC (62 BE)",
        notes="1 минута: объяснить GroupShuffleSplit по sign_id и почему убрали утечку видеокадров.",
    )
    _add_bullets(
        s4,
        [
            "GTSRB (Германия): 43 класса - нет синего квадратного пешеходного перехода РБ (5.16).",
            "Расширение базы: добавлены RTSD (119 классов СНГ/ГОСТ/СТБ) и BelgiumTSC (62 класса Европы).",
            "Итоговая объединённая выборка: 224 класса, 34 772 train / 11 109 test изображений.",
            "Честный сплит: в RTSD использован GroupShuffleSplit по sign_id - кадры одного трека не попадают одновременно в Train и Test.",
            "Подбор гиперпараметров: разреженность k-WTA подбиралась строго на Validation (20% train).",
        ],
        size=18,
    )

    snn_m = metrics.get("Fly Brain (Spiking LIF)", {})
    raw_m = metrics.get("Raw Pixels (LogReg)", {})
    cnn_m = metrics.get("SimpleCNN (ref)", {})
    s5 = _new_slide(
        "Результаты: сравнение с бейзлайнами (10 классов GTSRB)",
        f"Spiking LIF: {snn_m.get('accuracy', 0)*100:.2f}% | Raw LogReg: {raw_m.get('accuracy', 0)*100:.2f}% | SimpleCNN: {cnn_m.get('accuracy', 0)*100:.2f}%",
        notes="1 минута: показать comparison.png и t-SNE кластеры Kenyon Cells.",
    )
    if (RESULTS / "comparison.png").exists():
        s5.shapes.add_picture(str(RESULTS / "comparison.png"), PptxInches(0.6), PptxInches(1.5), width=PptxInches(6.0))
    if (RESULTS / "kc_activations_tsne.png").exists():
        s5.shapes.add_picture(str(RESULTS / "kc_activations_tsne.png"), PptxInches(6.8), PptxInches(1.4), width=PptxInches(5.9))

    best_sp = ablation.get("best_sparsity", 0.2)
    best_test = ablation.get("best_test_accuracy", 0.0)
    s6 = _new_slide(
        "Абляционные эксперименты: шум и разреженность k-WTA",
        f"Подбор sparsity на Validation: оптимум {int(best_sp*100)}% → Test Accuracy {best_test*100:.2f}%",
        notes="45 секунд: объяснить устойчивость к гауссову шуму и подбор k-WTA на Validation.",
    )
    if (RESULTS / "ablation_study.png").exists():
        s6.shapes.add_picture(str(RESULTS / "ablation_study.png"), PptxInches(0.9), PptxInches(1.55), width=PptxInches(11.4))

    fw_r = connectome.get("FlyWire v783 Connectome", {})
    fw_s = connectome.get("Shuffled Connectome", {})
    eu_m = metrics.get("Fly Brain Spiking (224 EU+CIS)", {})
    s7 = _new_slide(
        "Реальный коннектом FlyWire v783 и база Европа + СНГ",
        "Честные результаты и научные ограничения",
        notes="1 минута: рассказать про FlyWire 1.75M связей и результаты 224 классов.",
    )
    _add_bullets(
        s7,
        [
            f"FlyWire v783 (12 000 нейронов, {fw_r.get('n_synapses', 0):,} синапсов): Accuracy {fw_r.get('accuracy', 0)*100:.2f}% при активности всего {fw_r.get('active_pct', 0)}% нейронов (mean rate 0.1114).",
            f"Контроль (signed degree-preserving rewiring): Accuracy {fw_s.get('accuracy', 0)*100:.2f}%, но при втрое большей спайковой нагрузке ({fw_s.get('active_pct', 0)}% активных, rate 0.3582).",
            f"Европа + СНГ (224 класса, GroupShuffleSplit): общая Accuracy {eu_m.get('accuracy', 0)*100:.2f}%, по знакам СНГ/РБ - {eu_m.get('rtsd_accuracy', 0)*100:.2f}%.",
            "Ограничение: случайный маппинг входов в FlyWire по степени не воспроизводит ретинотопию - это направление дальнейшего развития.",
        ],
        size=17,
    )

    s8 = _new_slide(
        "Практическая реализация и выводы",
        "Живой инференс + дообучение под знаки РБ + воспроизводимые тесты",
        notes="45 секунд: подвести итоги, упомянуть dashboard.py, finetune_rb.py и 8 unit-тестов.",
    )
    _add_bullets(
        s8,
        [
            "Веб-панель (dashboard.py): живой статус обучения, загрузка фото знака с визуализацией омматидиев, ламины ON/OFF и границ лобулы.",
            "Инкрементальное дообучение (finetune_rb.py): добавление новых фото РБ с сохранением глобальных смещений классов.",
            "Надёжность кода: 10 unit-тестов (unittest) + GitHub Actions CI, фиксированные seeds, воспроизводимая конфигурация.",
            "Итог: биоинспирированная спайковая модель мухи успешно решает многоклассовую классификацию дорожных знаков и превосходит линейный и базовый CNN-бейзлайны на 10 классах GTSRB (94.51%).",
        ],
        size=18,
    )

    out_pptx = DOCS / "Презентация_Дрозофила_ОМО.pptx"
    prs.save(str(out_pptx))
    return out_pptx


def main() -> None:
    metrics = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
    ablation = json.loads((RESULTS / "ablation.json").read_text(encoding="utf-8"))
    connectome = json.loads((RESULTS / "connectome_metrics.json").read_text(encoding="utf-8"))

    docx_path = build_docx(metrics, ablation, connectome)
    pptx_path = build_pptx(metrics, ablation, connectome)
    print("Созданы документы:")
    print(" -", docx_path)
    print(" -", pptx_path)


if __name__ == "__main__":
    main()
