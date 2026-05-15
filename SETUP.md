# Установка и запуск (VTB Hackathon)

Репозиторий: [github.com/ArtemBotsman/VTB-huckaton](https://github.com/ArtemBotsman/VTB-huckaton)

## 1. Клонирование

```bash
git clone https://github.com/ArtemBotsman/VTB-huckaton.git
cd VTB-huckaton
```

## 2. Окружение Python

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
```

## 3. Данные

В репозитории **уже есть** (результаты и сэмплы):

| Файл | Назначение |
|------|------------|
| `data2.xlsx` | Упрощённые `data` + `target` (быстрый старт) |
| `Датасеты/Данные для продвинутого анализа/target.parquet` | Целевая аудитория |
| `outputs/chk02_h3_features.parquet` | Агрегаты по H3 + `y` + `atm_demand_proba` |
| `outputs/figures/*.png` | EDA-графики |
| `outputs/data_target_analysis_report.md` | Текстовый отчёт по данным |
| `outputs/priority_placement_map.html` | Карта Priority |
| `external_data/kaggle/demo_bank_points_moscow.csv` | Демо-точки банков |

**Нужно добавить локально** (слишком большой для GitHub):

- `Датасеты/Данные для продвинутого анализа/data.parquet` (~136 MB) — полные транзакции из кейса.

Положите файл по этому пути — ноутбуки `02_*` найдут его через `rglob`.

## 4. Рекомендуемый запуск (быстро)

### A. Единый ML-пайплайн (без долгого OSM)

```bash
jupyter notebook atm_placement_model.ipynb
```

В Jupyter: **Kernel → Restart & Run All**.

Результаты:

- `outputs/atm_placement_scores.csv`
- `outputs/atm_placement_top30.csv`
- `outputs/atm_placement_map.html`

### B. EDA по parquet

```bash
python3 scripts/analyze_data_target.py
```

Графики: `outputs/figures/` (01–08).

### C. Карта Priority (если есть `data.parquet`)

```bash
python3 scripts/build_priority_placement_map.py
```

Откройте `outputs/priority_placement_map.html` в браузере.

## 5. Полный пайплайн с OSM (долго)

1. `02a_data_h3_checkpoint.ipynb` → Run All → `outputs/chk02_h3_features.parquet`
2. `02b_osm_scoring_from_checkpoint.ipynb` → Run All (OSM кэш: `outputs/chk02_osm_gdfs.pkl`)

В ячейке OSM держите `OSM_USE_DEMO = True` для быстрой проверки или `OSM_FACTORS_MODE = "atm_only"` для одного запроса Overpass.

Пересборка ноутбуков из шаблона:

```bash
python3 scripts/generate_02_notebook.py
```

## 6. Структура репозитория

```
VTB-huckaton/
├── atm_placement_model.ipynb   # главный ноутбук
├── data2.xlsx
├── requirements.txt
├── SETUP.md
├── README.md                   # формулы Priority, ML, промпт для схемы
├── scripts/
├── outputs/figures/            # PNG-результаты анализа
├── external_data/kaggle/
└── Датасеты/.../target.parquet
```

## 7. Частые проблемы

| Проблема | Решение |
|----------|---------|
| Нет `data.parquet` | Используйте `data2.xlsx` или `atm_placement_model.ipynb` |
| OSM часами | `OSM_USE_DEMO=True` или только `atm_placement_model.ipynb` |
| Ошибка `classify_points` / geometry | Перезапустите kernel; в §11 подгружается `scripts/nb02_classify_points.py` |
