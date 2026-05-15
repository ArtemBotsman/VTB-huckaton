# Внешние данные (Kaggle и аналоги)

Ноутбук `atm_placement_model.ipynb` работает **без** этих файлов (демо-точки банков встроены).
Положите CSV сюда, чтобы усилить признаки конкуренции.

## Рекомендуемые датасеты Kaggle

| Датасет | Зачем | Ссылка |
|--------|--------|--------|
| Bank locations (lat/lon) | Плотность чужих отделений/банкоматов, расстояния | https://www.kaggle.com/datasets/drintoul/bank-locations-by-city-state-zip-and-lat-long |
| Bank branches business data | Альтернатива: адреса филиалов | https://www.kaggle.com/datasets/bhanuprakash08/bank-branches-business-data |
| OSM Overpass (ноутбук-пример) | Как качать POI без osmnx-марафона | https://www.kaggle.com/code/maxim75/loading-data-from-osm-using-overpass-api |

## Как подключить

1. Скачайте датасет с Kaggle (нужен API token или веб-загрузка).
2. Сохраните как `external_data/kaggle/bank_locations.csv` с колонками **`lat`**, **`lon`** (и опционально `name`, `brand`).
3. Перезапустите ноутбук — ячейка «Внешние банки» подхватит файл.

Файл `demo_bank_points_moscow.csv` — синтетическая демо-сетка вокруг Москвы, если Kaggle не используете.
