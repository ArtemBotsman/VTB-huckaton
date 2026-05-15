#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Генерирует atm_placement_model.ipynb — единый рабочий пайплайн без OSM."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "atm_placement_model.ipynb"


def md(s: str) -> dict:
    if not s.endswith("\n"):
        s += "\n"
    return {"cell_type": "markdown", "metadata": {}, "source": [s]}


def code(s: str) -> dict:
    if not s.endswith("\n"):
        s += "\n"
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [s],
    }


CELLS: list[dict] = []

CELLS.append(
    md(
        """# Размещение банкоматов: одна модель, один ноутбук

## Идея (без тяжёлого OSM)

1. **Единица анализа** — H3-ячейка (~район 100–500 м).
2. **Цель (y)** — в ячейке есть хотя бы один **целевой клиент** из `target` (бинарная задача: «здесь уже есть спрос на продукт»).
3. **Признаки** — только из **ваших транзакций** (`data2.xlsx` / `chk02_h3_features.parquet`) + **гео конкурентов** из CSV (Kaggle или демо `demo_bank_points_moscow.csv`):
   - объём и число операций, уникальные клиенты;
   - расстояние до ближайшего чужого банка/ATM (haversine);
   - число точек конкурентов в радиусе 1 км.
4. **Модель** — `HistGradientBoostingClassifier`: учится отличать ячейки с `y=1` от `y=0`.
5. **Скоринг** — `model_proba` (вероятность спроса) + правило **Priority** (спрос ↑, конкуренция ↓, «дыра» в покрытии ↑).
6. **Выход** — таблица `outputs/atm_placement_scores.csv` и карта `outputs/atm_placement_map.html`.

## Kaggle / внешние данные (опционально)

| Источник | Что даёт | Ссылка |
|----------|----------|--------|
| Bank locations lat/lon | Точки банков США/мир — для признаков конкуренции | https://www.kaggle.com/datasets/drintoul/bank-locations-by-city-state-zip-and-lat-long |
| Bank branches business | Филиалы с адресами | https://www.kaggle.com/datasets/bhanuprakash08/bank-branches-business-data |
| Overpass API (ноутбук) | Пример загрузки POI без osmnx-марафона | https://www.kaggle.com/code/maxim75/loading-data-from-osm-using-overpass-api |

Положите CSV в `external_data/kaggle/bank_locations.csv` (колонки `lat`, `lon`). Иначе используется **демо** по Москве.

## Как работает модель на инференсе

Для каждой H3-ячейки считаем признаки → модель выдаёт **P(y=1)** → комбинируем с Priority → сортируем ячейки **без** своего ВТБ (если есть колонка) / с высоким спросом и низкой конкуренцией → top-N на карте."""
    )
)

CELLS.append(
    code(
        r"""import subprocess
import sys
from pathlib import Path

def pip_install(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

for pkg in ("pandas", "openpyxl", "pyarrow", "h3", "scikit-learn", "folium", "branca"):
    try:
        __import__(pkg if pkg != "openpyxl" else "openpyxl")
    except ImportError:
        pip_install(pkg)

import numpy as np
import pandas as pd
import h3
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import BallTree

import folium
from folium.plugins import MarkerCluster

BASE = Path(".").resolve()
OUT_DIR = BASE / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
KAGGLE_DIR = BASE / "external_data" / "kaggle"
KAGGLE_DIR.mkdir(parents=True, exist_ok=True)

DATA2_XLSX = BASE / "data2.xlsx"
CHK_PQ = OUT_DIR / "chk02_h3_features.parquet"
BANK_CSV = KAGGLE_DIR / "bank_locations.csv"
DEMO_BANK_CSV = KAGGLE_DIR / "demo_bank_points_moscow.csv"

print("BASE:", BASE)
print("data2:", DATA2_XLSX.exists(), "| chk:", CHK_PQ.exists())"""
    )
)

CELLS.append(md("## 1. Загрузка H3-таблицы"))
CELLS.append(
    code(
        r"""def h3_to_latlon(hx: str):
    if hasattr(h3, "cell_to_latlng"):
        la, lo = h3.cell_to_latlng(hx)
    else:
        la, lo = h3.h3_to_geo(hx)
    return float(la), float(lo)


def load_h3_table() -> pd.DataFrame:
    if CHK_PQ.exists():
        df = pd.read_parquet(CHK_PQ)
        need = {"h3_index", "center_lat", "center_lon", "tx_sum_total", "tx_count_total", "unique_customers", "y"}
        if need.issubset(df.columns):
            out = df[list(need)].copy()
            out = out.rename(
                columns={
                    "tx_sum_total": "tx_sum",
                    "tx_count_total": "tx_cnt",
                    "unique_customers": "customers",
                }
            )
            if "atm_demand_proba" in df.columns:
                out["atm_demand_proba"] = df["atm_demand_proba"]
            print("Источник: chk02_h3_features.parquet", out.shape)
            return out

    if not DATA2_XLSX.exists():
        raise FileNotFoundError("Нужен data2.xlsx или outputs/chk02_h3_features.parquet")

    data_df = pd.read_excel(DATA2_XLSX, sheet_name="data")
    target_df = pd.read_excel(DATA2_XLSX, sheet_name="target")
    agg = data_df.groupby("h3_index").agg(
        tx_sum=("sum", "sum"),
        tx_cnt=("count", "sum"),
        customers=("customer_id", "nunique"),
    ).reset_index()
    y_cnt = target_df.groupby("h3_index").size().rename("target_rows").reset_index()
    out = agg.merge(y_cnt, on="h3_index", how="left").fillna({"target_rows": 0})
    out["y"] = (out["target_rows"] > 0).astype(int)
    latlon = out["h3_index"].astype(str).map(lambda x: pd.Series(dict(zip(["center_lat", "center_lon"], h3_to_latlon(x)))))
    out = pd.concat([out, latlon], axis=1)
    print("Источник: data2.xlsx", out.shape)
    return out


h3_df = load_h3_table()
h3_df.head()"""
    )
)

CELLS.append(md("## 2. Внешние банки (Kaggle CSV или демо)"))
CELLS.append(
    code(
        r"""def load_banks() -> pd.DataFrame:
  path = BANK_CSV if BANK_CSV.exists() else DEMO_BANK_CSV
  if not path.exists():
      raise FileNotFoundError("Нет bank_locations.csv и demo_bank_points_moscow.csv")
  df = pd.read_csv(path)
  for c in ("lat", "lon"):
      if c not in df.columns:
          raise ValueError(f"{path.name}: нужны колонки lat, lon")
  df = df.dropna(subset=["lat", "lon"]).copy()
  df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
  df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
  df = df.dropna(subset=["lat", "lon"])
  if "brand" not in df.columns:
      df["brand"] = ""
  df["is_vtb"] = df["brand"].astype(str).str.lower().str.contains("втб|vtb", regex=True, na=False)
  print("Банки:", path.name, "| точек:", len(df), "| ВТБ:", df["is_vtb"].sum())
  return df


banks = load_banks()
banks.head()"""
    )
)

CELLS.append(md("## 3. Гео-признаки (расстояния, конкуренты)"))
CELLS.append(
    code(
        r"""EARTH_R = 6371008.8


def haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


src = h3_df[["center_lat", "center_lon"]].astype(float)
comp = banks[~banks["is_vtb"]]
vtb = banks[banks["is_vtb"]]

def nearest_dist_m(target: pd.DataFrame) -> np.ndarray:
    if len(target) == 0:
        return np.full(len(src), np.nan)
    s_rad = np.radians(src.values)
    t_rad = np.radians(target[["lat", "lon"]].astype(float).values)
    tree = BallTree(t_rad, metric="haversine")
    d, _ = tree.query(s_rad, k=1)
    return (d[:, 0] * EARTH_R).astype(float)


def count_within_m(target: pd.DataFrame, radius_m: float) -> np.ndarray:
    if len(target) == 0:
        return np.zeros(len(src), dtype=int)
    s_rad = np.radians(src.values)
    t_rad = np.radians(target[["lat", "lon"]].astype(float).values)
    tree = BallTree(t_rad, metric="haversine")
    r_rad = radius_m / EARTH_R
    return tree.query_radius(s_rad, r=r_rad, count_only=True).astype(int)


h3_df["dist_competitor_m"] = nearest_dist_m(comp)
h3_df["dist_vtb_m"] = nearest_dist_m(vtb)
h3_df["competitors_1km"] = count_within_m(comp, 1000)
h3_df["vtb_1km"] = count_within_m(vtb, 1000)
h3_df[["h3_index", "dist_competitor_m", "competitors_1km", "dist_vtb_m"]].head()"""
    )
)

CELLS.append(md("## 4. Обучение классификатора"))
CELLS.append(
    code(
        r"""def minmax_norm(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    if s.notna().sum() == 0:
        return pd.Series(0.0, index=s.index)
    lo, hi = float(s.min()), float(s.max())
    if hi <= lo:
        return pd.Series(0.0, index=s.index)
    return (s - lo) / (hi - lo)


feature_cols = [
    "tx_sum",
    "tx_cnt",
    "customers",
    "dist_competitor_m",
    "competitors_1km",
    "dist_vtb_m",
    "vtb_1km",
]
if "atm_demand_proba" in h3_df.columns:
    feature_cols.append("atm_demand_proba")

X = h3_df[feature_cols].fillna(0).astype(float)
y = h3_df["y"].astype(int)

X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, h3_df.index, test_size=0.25, random_state=42, stratify=y if y.nunique() > 1 else None
)

clf = HistGradientBoostingClassifier(max_depth=6, learning_rate=0.08, max_iter=200, random_state=42)
clf.fit(X_train, y_train)

proba = clf.predict_proba(X)[:, 1]
h3_df["model_proba"] = proba

if y_test.nunique() > 1:
    p_test = clf.predict_proba(X_test)[:, 1]
    print("ROC-AUC:", round(roc_auc_score(y_test, p_test), 4))
    print("PR-AUC:", round(average_precision_score(y_test, p_test), 4))
else:
    print("Один класс в y — метрики ROC пропущены")

h3_df[["h3_index", "y", "model_proba"]].sort_values("model_proba", ascending=False).head(10)"""
    )
)

CELLS.append(md("## 5. Priority и top-кандидаты"))
CELLS.append(
    code(
        r"""h3_df["demand_norm"] = minmax_norm(np.log1p(h3_df["tx_sum"].clip(lower=0)))
h3_df["traffic_proxy"] = minmax_norm(h3_df["tx_cnt"])
h3_df["competition"] = minmax_norm(h3_df["competitors_1km"]) + 0.5 * (
    1 - minmax_norm(h3_df["dist_competitor_m"].fillna(h3_df["dist_competitor_m"].max()))
)
h3_df["coverage_gap"] = minmax_norm(h3_df["dist_vtb_m"].fillna(0)) * (1 - minmax_norm(h3_df["vtb_1km"]))

h3_df["priority_score"] = (
    0.35 * minmax_norm(h3_df["model_proba"])
    + 0.25 * h3_df["demand_norm"]
    + 0.20 * h3_df["coverage_gap"]
    + 0.10 * h3_df["traffic_proxy"]
    - 0.10 * h3_df["competition"]
)

# Кандидаты: высокий priority и мало своих ВТБ рядом
cand = h3_df[(h3_df["vtb_1km"] <= 0) | (h3_df["dist_vtb_m"].fillna(1e9) > 400)].copy()
cand = cand.sort_values("priority_score", ascending=False).reset_index(drop=True)
cand["rank"] = np.arange(1, len(cand) + 1)
top = cand.head(30)

out_csv = OUT_DIR / "atm_placement_scores.csv"
h3_df.to_csv(out_csv, index=False)
top.to_csv(OUT_DIR / "atm_placement_top30.csv", index=False)
print("Сохранено:", out_csv.resolve())
top[["rank", "h3_index", "priority_score", "model_proba", "tx_sum", "competitors_1km"]]"""
    )
)

CELLS.append(md("## 6. Карта (folium)"))
CELLS.append(
    code(
        r"""def h3_boundary(hx):
    if hasattr(h3, "cell_to_boundary"):
        b = h3.cell_to_boundary(hx)
        return [(float(la), float(lo)) for la, lo in b]
    b = h3.h3_to_geo_boundary(hx)
    return [(float(la), float(lo)) for la, lo in b]


c_lat = float(h3_df["center_lat"].mean())
c_lon = float(h3_df["center_lon"].mean())
m = folium.Map(location=[c_lat, c_lon], zoom_start=11, tiles="cartodbpositron")

cluster = MarkerCluster(name="Top-30 кандидаты").add_to(m)
for _, r in top.iterrows():
    folium.CircleMarker(
        location=[float(r["center_lat"]), float(r["center_lon"])],
        radius=8,
        color="#c0392b",
        fill=True,
        fill_color="#e74c3c",
        popup=f"rank {int(r['rank'])}<br>priority {r['priority_score']:.3f}<br>proba {r['model_proba']:.3f}",
    ).add_to(cluster)

for _, r in banks.iterrows():
    color = "#1a5276" if r["is_vtb"] else "#7f8c8d"
    folium.CircleMarker(
        location=[float(r["lat"]), float(r["lon"])],
        radius=4,
        color=color,
        fill=True,
        fill_opacity=0.7,
        popup=str(r.get("name", r.get("brand", "bank"))),
    ).add_to(m)

map_path = OUT_DIR / "atm_placement_map.html"
m.save(str(map_path))
print("Карта:", map_path.resolve())
m"""
    )
)

CELLS.append(
    md(
        """## 7. Краткий вывод для защиты

- **Данные:** транзакции и target по H3 из кейса ВТБ; конкуренты — Kaggle CSV или демо-точки.
- **Модель:** градиентный бустинг по табличным признакам → вероятность «ячейка с целевым спросом».
- **Бизнес-скор:** Priority = спрос + «дыра» в покрытии ВТБ − плотность конкурентов.
- **Результат:** ранжированный список ячеек и HTML-карта для презентации.

Дальше можно подменить `demo_bank_points_moscow.csv` на реальный выгруз Kaggle или OSM-точки только по ATM (`amenity=atm`) в узком bbox — без полного пайплайна 02_*."""
    )
)

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"},
    },
    "cells": CELLS,
}

OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("Wrote", OUT)
