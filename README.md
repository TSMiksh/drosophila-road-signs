# Распознавание дорожных знаков моделью мозга плодовой мухи (*Drosophila melanogaster*)

Проект по ОМО: классификация дорожных знаков (объединённый benchmark из исходных категорий СНГ `RTSD` + Европа `GTSRB` и `BelgiumTSC`, без автоматической семантической унификации под стандарт РБ СТБ 1140-2013) с помощью биоинспирированной модели зрительной доли и грибовидных тел дрозофилы, а также реального коннектома FlyWire v783.

## Архитектура
1. **Сетчатка, ламина и лобула (`src/preprocessing.py`):** ресайз до `28×28` (784 омматидия), 3 цветовых канала + локальный контраст DoG (**ON/OFF** каналы) + 4 канала ориентированных границ (0°, 45°, 90°, 135°).
2. **Грибовидные тела (`src/fly_model.py`):** L2 gain control, разреженная случайная проекция в `8000` **Kenyon Cells** (`k_in=24`) + строгое латеральное торможение **APL (k-WTA, до 5% нейронов на каждом шаге LIF)** и спайковый режим **LIF с дискретным Bernoulli rate coding** (дискретным приближением Poisson spike train).
3. **Реальный коннектом (`src/connectome_model.py`):** резервуар из 12 000 нейронов ядра FlyWire v783 (возбуждающие и тормозные синапсы).
4. **Декодер MBON (`src/train_eval.py`, `src/train_europe_cis.py`):** линейный классификатор (`LogisticRegression` / `TorchLinearMBON`) поверх разреженных активаций.

## Запуск
```powershell
# 1. Быстрый прогон на GTSRB (10 классов + спайковый LIF + бейзлайны)
.\.venv\Scripts\python.exe -m src.train_eval --subset-10 --run-spiking

# 2. Объединённое обучение Европа + СНГ (RTSD + GTSRB + BelgiumTSC)
.\.venv\Scripts\python.exe -m src.train_europe_cis

# 3. Абляционные эксперименты (шум + подбор k-WTA по validation)
.\.venv\Scripts\python.exe -m src.ablation

# 4. Тест реального коннектома FlyWire v783 против degree-preserving контроля
.\.venv\Scripts\python.exe -m src.eval_connectome

# 5. Панель статуса и живого теста знаков (http://127.0.0.1:8765)
.\.venv\Scripts\python.exe dashboard.py
```

## Дообучение на новых фотографиях знаков РБ
1. Положите фото в `data/custom_rb/<название_класса>/`.
2. Запустите дообучение MBON-слоя:
```powershell
.\.venv\Scripts\python.exe finetune_rb.py --mode merge-base
```

## Проверка и воспроизводимость

После изменения кодирования, разбиения данных или структуры графа необходимо переобучить модель и повторить эксперименты. Старые JSON/PNG в `results/` — исторические результаты; они не подтверждают качество новой реализации. Новые запуски сохраняют изолированные снимки в `results/runs/<run_id>/`. Генератор отчёта и презентации (`scripts/generate_docs.py`) поддерживает флаг `--run-id <run_id>`.

```bash
python -m unittest discover -s tests -v
python -m src.train_eval --run-spiking
python -m src.train_europe_cis
python -m src.ablation
python -m src.eval_connectome
python scripts/generate_docs.py
```

См. [AUDIT.md](AUDIT.md) для списка ограничений и необходимых проверок. Используются исходные категории датасетов, не обязательно уникальные семантические типы знаков. RTSD не является независимым белорусским тестовым набором.
