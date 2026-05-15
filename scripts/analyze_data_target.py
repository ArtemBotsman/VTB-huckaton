#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EDA по data.parquet и target.parquet: метрики и PNG в outputs/figures/.
Запуск: python3 scripts/analyze_data_target.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
DATA_PQ = BASE / "Датасеты" / "Данные для продвинутого анализа" / "data.parquet"
TARGET_PQ = BASE / "Датасеты" / "Данные для продвинутого анализа" / "target.parquet"
OUT_DIR = BASE / "outputs" / "figures"
REPORT = BASE / "outputs" / "data_target_analysis_report.md"

# Палитра: тёмно-синие (без жёлтого/оранжевого)
C_DARK = "#0d2137"
C_MAIN = "#1a5276"
C_MID = "#2471a3"
C_LIGHT = "#5dade2"
C_PALE = "#aed6f1"
C_LINE = "#85c1e9"
CMAP_MAP = "Blues"  # для 08_top500_h3_map


def ensure(pkg: str, pip_name: str | None = None) -> None:
    try:
        __import__(pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pip_name or pkg])


def ensure_h3():
    ensure("h3")
    return __import__("h3")


def h3_to_latlon(hx: str) -> tuple[float, float]:
    h3 = ensure_h3()
    if hasattr(h3, "cell_to_latlng"):
        la, lo = h3.cell_to_latlng(hx)
    else:
        la, lo = h3.h3_to_geo(hx)
    return float(la), float(lo)


def main() -> None:
    ensure("matplotlib")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.figsize": (10, 6),
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "font.family": "DejaVu Sans",
        }
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Читаем parquet...")
    data = pd.read_parquet(
        DATA_PQ,
        columns=["h3_index", "customer_id", "datetime_id", "count", "sum", "avg", "mcc_code"],
    )
    target = pd.read_parquet(TARGET_PQ)

    # --- что можно извлечь (для отчёта) ---
    n_rows = len(data)
    n_h3 = data["h3_index"].nunique()
    n_cust = data["customer_id"].nunique()
    n_tgt_pairs = len(target)
    n_tgt_h3 = target["h3_index"].nunique()
    n_tgt_cust = target["customer_id"].nunique()

    # Типичная «стоимость операции» (сумма в рублях по полю sum)
    med_tx = float(data["sum"].median())
    mean_tx = float(data["sum"].mean())
    med_avg_field = float(data["avg"].median())
    mean_avg_field = float(data["avg"].mean())

    h3_agg = (
        data.groupby("h3_index", as_index=False)
        .agg(
            turnover=("sum", "sum"),
            operations=("count", "sum"),
            tx_median=("sum", "median"),
            tx_mean=("sum", "mean"),
            customers=("customer_id", "nunique"),
            mcc_types=("mcc_code", "nunique"),
        )
    )
    tgt_h3_set = set(target["h3_index"].astype(str))
    h3_agg["has_target"] = h3_agg["h3_index"].astype(str).isin(tgt_h3_set)

    # «Банкомат» = H3-ячейка (прокси точки); медиана/средний оборот ячейки
    med_cell_turnover = float(h3_agg["turnover"].median())
    mean_cell_turnover = float(h3_agg["turnover"].mean())
    med_cell_tx_median = float(h3_agg["tx_median"].median())
    mean_cell_tx_mean = float(h3_agg["tx_mean"].mean())

    tgt_cells = h3_agg[h3_agg["has_target"]]
    other_cells = h3_agg[~h3_agg["has_target"]]
    med_turnover_target_h3 = float(tgt_cells["turnover"].median())
    mean_turnover_target_h3 = float(tgt_cells["turnover"].mean())
    med_turnover_other_h3 = float(other_cells["turnover"].median()) if len(other_cells) else float("nan")

    # Целевые клиенты: транзакции в парах (h3, customer) из target
    tgt_keys = target.drop_duplicates()
    data_tgt = data.merge(tgt_keys, on=["h3_index", "customer_id"], how="inner")
    data_other = data.merge(tgt_keys, on=["h3_index", "customer_id"], how="left", indicator=True)
    data_other = data_other[data_other["_merge"] == "left_only"].drop(columns=["_merge"])

    med_tx_target_pair = float(data_tgt["sum"].median()) if len(data_tgt) else float("nan")
    mean_tx_target_pair = float(data_tgt["sum"].mean()) if len(data_tgt) else float("nan")
    med_tx_other = float(data_other["sum"].median()) if len(data_other) else float("nan")

    mcc_stats = (
        data.groupby("mcc_code")
        .agg(ops=("sum", "size"), turnover=("sum", "sum"), med_sum=("sum", "median"))
        .sort_values("ops", ascending=False)
    )

    # --- графики ---
    fig_paths: list[str] = []

    # 1. Распределение суммы операции
    fig, ax = plt.subplots()
    s = data["sum"].clip(upper=data["sum"].quantile(0.99))
    ax.hist(s, bins=80, color=C_MID, edgecolor="white", alpha=0.9)
    ax.axvline(med_tx, color=C_DARK, ls="--", lw=2, label=f"медиана = {med_tx:,.0f}")
    ax.axvline(mean_tx, color=C_LIGHT, ls="--", lw=2, label=f"среднее = {mean_tx:,.0f}")
    ax.set_xlabel("Сумма операции (sum)")
    ax.set_ylabel("Число записей")
    ax.set_title("Распределение суммы одной операции")
    ax.legend()
    fig.tight_layout()
    p1 = OUT_DIR / "01_tx_sum_distribution.png"
    fig.savefig(p1, dpi=140)
    plt.close(fig)
    fig_paths.append(p1.name)

    # 2. Log turnover per H3
    fig, ax = plt.subplots()
    ax.hist(np.log1p(h3_agg["turnover"]), bins=60, color=C_MAIN, edgecolor="white", alpha=0.9)
    ax.axvline(np.log1p(med_cell_turnover), color=C_DARK, ls="--", lw=2, label="медиана оборота ячейки")
    ax.set_xlabel("log(1 + оборот ячейки)")
    ax.set_ylabel("Число H3-ячеек")
    ax.set_title("Оборот по H3-ячейкам (прокси «экономики точки»)")
    ax.legend()
    fig.tight_layout()
    p2 = OUT_DIR / "02_h3_turnover_log_hist.png"
    fig.savefig(p2, dpi=140)
    plt.close(fig)
    fig_paths.append(p2.name)

    # 3. Target vs non-target H3 boxplot
    fig, ax = plt.subplots()
    groups = [
        np.log1p(other_cells["turnover"].values) if len(other_cells) else np.array([]),
        np.log1p(tgt_cells["turnover"].values),
    ]
    labels = ["без target", "с target"]
    bp = ax.boxplot(groups, tick_labels=labels, patch_artist=True)
    for patch, c in zip(bp["boxes"], [C_PALE, C_MAIN]):
        patch.set_facecolor(c)
        patch.set_edgecolor(C_DARK)
    ax.set_ylabel("log(1 + оборот)")
    ax.set_title("Оборот H3: ячейки с целевыми клиентами vs остальные")
    fig.tight_layout()
    p3 = OUT_DIR / "03_target_vs_other_h3_turnover.png"
    fig.savefig(p3, dpi=140)
    plt.close(fig)
    fig_paths.append(p3.name)

    # 4. MCC top categories
    top_mcc = mcc_stats.head(12)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(top_mcc.index.astype(str), top_mcc["ops"].values, color=C_MID)
    ax.invert_yaxis()
    ax.set_xlabel("Число операций")
    ax.set_title("Топ MCC-кодов по числу операций")
    fig.tight_layout()
    p4 = OUT_DIR / "04_mcc_top12.png"
    fig.savefig(p4, dpi=140)
    plt.close(fig)
    fig_paths.append(p4.name)

    # 5. datetime_id buckets
    dt_agg = data.groupby("datetime_id").agg(ops=("sum", "size"), turnover=("sum", "sum")).reset_index()
    fig, ax = plt.subplots()
    ax.bar(dt_agg["datetime_id"].astype(str), dt_agg["turnover"], color=C_MAIN, edgecolor=C_DARK)
    ax.set_xlabel("datetime_id (временной бакет)")
    ax.set_ylabel("Суммарный оборот")
    ax.set_title("Оборот по временным интервалам")
    fig.tight_layout()
    p5 = OUT_DIR / "05_turnover_by_datetime.png"
    fig.savefig(p5, dpi=140)
    plt.close(fig)
    fig_paths.append(p5.name)

    # 6. Scatter customers vs turnover
    fig, ax = plt.subplots(figsize=(9, 6))
    sub = h3_agg.sample(min(3000, len(h3_agg)), random_state=42)
    colors = np.where(sub["has_target"], C_DARK, C_PALE)
    ax.scatter(sub["customers"], np.log1p(sub["turnover"]), c=colors, alpha=0.55, s=20, edgecolors="none")
    ax.set_xlabel("Уникальных клиентов в ячейке")
    ax.set_ylabel("log(1 + оборот)")
    ax.set_title("Клиенты vs оборот (тёмно-синий = есть target)")
    fig.tight_layout()
    p6 = OUT_DIR / "06_customers_vs_turnover.png"
    fig.savefig(p6, dpi=140)
    plt.close(fig)
    fig_paths.append(p6.name)

    # 7. Pareto H3
    sorted_turn = h3_agg["turnover"].sort_values(ascending=False).values
    cum = np.cumsum(sorted_turn) / sorted_turn.sum()
    fig, ax = plt.subplots()
    ax.plot(np.arange(1, len(cum) + 1) / len(cum) * 100, cum * 100, color=C_DARK, lw=2.5)
    ax.axhline(80, color=C_MID, ls=":", lw=1.5, label="80% оборота")
    idx80 = int(np.searchsorted(cum, 0.8)) + 1
    ax.axvline(idx80 / len(cum) * 100, color=C_LIGHT, ls=":", lw=1.5, label=f"~{idx80} ячеек")
    ax.set_xlabel("% H3-ячеек (отсорт. по обороту)")
    ax.set_ylabel("% совокупного оборота")
    ax.set_title("Концентрация оборота по ячейкам (Парето)")
    ax.legend()
    fig.tight_layout()
    p7 = OUT_DIR / "07_pareto_h3_turnover.png"
    fig.savefig(p7, dpi=140)
    plt.close(fig)
    fig_paths.append(p7.name)

    # 8. Map top 500 cells by turnover
    try:
        top_map = h3_agg.nlargest(500, "turnover").copy()
        latlon = top_map["h3_index"].astype(str).apply(lambda x: pd.Series(dict(zip(["lat", "lon"], h3_to_latlon(x)))))
        top_map = pd.concat([top_map, latlon], axis=1)
        fig, ax = plt.subplots(figsize=(8, 8))
        sc = ax.scatter(
            top_map["lon"],
            top_map["lat"],
            c=np.log1p(top_map["turnover"]),
            cmap=CMAP_MAP,
            vmin=np.log1p(top_map["turnover"]).min(),
            vmax=np.log1p(top_map["turnover"]).max(),
            s=28,
            alpha=0.85,
            edgecolors=C_DARK,
            linewidths=0.15,
        )
        plt.colorbar(sc, ax=ax, label="log(1+оборот)")
        ax.set_facecolor("#f4f6f9")
        ax.set_xlabel("Долгота")
        ax.set_ylabel("Широта")
        ax.set_title("Топ-500 H3 по обороту (центры ячеек, палитра Blues)")
        fig.tight_layout()
        p8 = OUT_DIR / "08_top500_h3_map.png"
        fig.savefig(p8, dpi=140)
        plt.close(fig)
        fig_paths.append(p8.name)
    except Exception as e:
        print("Карта H3 пропущена:", e)

    # --- отчёт ---
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Анализ data.parquet и target.parquet\n",
        "\n## Что есть в данных\n",
        f"- **data.parquet**: {n_rows:,} строк, {n_h3:,} H3-ячеек, {n_cust:,} клиентов.\n",
        f"- **target.parquet**: {n_tgt_pairs:,} пар (h3_index, customer_id) — целевые клиенты в ячейках; "
        f"{n_tgt_h3:,} ячеек, {n_tgt_cust:,} уникальных клиентов.\n",
        "- Поля: `sum`, `avg`, `count` — сумма/среднее/число операций; `mcc_code` — категория MCC; `datetime_id` — временной бакет (0–3).\n",
        "\n> В данных **нет** отдельного ID банкомата. Ниже «точка» = **H3-ячейка**, «стоимость операции» = поле **sum**.\n",
        "\n## Что такое target (таргет в ячейках)\n",
        "\n**`target.parquet`** — это не «стоимость банкомата», а **метки целевой аудитории**:\n",
        "- каждая строка = пара **`(h3_index, customer_id)`**;\n",
        "- означает: **этот клиент относится к целевой группе и связан с этой H3-ячейкой** (по заданию хакатона — кандидаты на продукт / зона интереса банка).\n",
        "\nВ анализе и на графиках **«с target»** = H3-ячейка, в которой **есть хотя бы одна** такая пара из `target.parquet` "
        f"({n_tgt_h3:,} ячеек из {n_h3:,}).\n",
        "\nДля **модели** (ноутбук `atm_placement_model.ipynb`) часто берут бинарный **`y = 1`**, если в ячейке есть target-клиент, иначе **`y = 0`**.\n",
        "\n## Что показывает `08_top500_h3_map.png`\n",
        "\n- Берём **500 H3-ячеек с максимальным оборотом** (сумма поля `sum` по всем операциям в ячейке).\n",
        "- Для каждой ячейки считаем **центр** по индексу H3 → точка на карте (широта/долгота).\n",
        "- **Цвет точки** = log(1 + оборот): **темнее синий** = выше оборот (палитра **Blues**, без жёлтого).\n",
        "- Это **не** расположение реальных банкоматов, а **«горячие» зоны спроса** по транзакциям в сетке H3 (Москва и окрестности).\n",
        "\n## Ключевые метрики (стоимость / оборот)\n",
        "\n### Одна операция (все записи data)\n",
        f"| Метрика | sum (руб.) | avg (поле avg) |\n",
        f"|--------|------------|----------------|\n",
        f"| **Медиана** | {med_tx:,.2f} | {med_avg_field:,.2f} |\n",
        f"| **Среднее** | {mean_tx:,.2f} | {mean_avg_field:,.2f} |\n",
        "\n### H3-ячейка как прокси «банкомата / точки»\n",
        f"| Метрика | Оборот ячейки (sum) | Медиана sum внутри ячейки |\n",
        f"|--------|---------------------|-------------------------|\n",
        f"| **Медиана по ячейкам** | {med_cell_turnover:,.2f} | {med_cell_tx_median:,.2f} |\n",
        f"| **Среднее по ячейкам** | {mean_cell_turnover:,.2f} | {mean_cell_tx_mean:,.2f} |\n",
        "\n### Ячейки с целевыми клиентами (target)\n",
        f"- Медиана оборота ячейки **с target**: {med_turnover_target_h3:,.2f} руб.\n",
        f"- Средний оборот ячейки **с target**: {mean_turnover_target_h3:,.2f} руб.\n",
        f"- Медиана оборота ячейки **без target**: {med_turnover_other_h3:,.2f} руб.\n",
        f"- Медиана суммы операции в **целевых парах** (h3, customer): {med_tx_target_pair:,.2f} руб.\n",
        f"- Медиана суммы операции **вне** целевых пар: {med_tx_other:,.2f} руб.\n",
        "\n## Что ещё можно извлечь\n",
        "1. **Спрос по географии** — агрегаты по H3 + карта (оборот, клиенты).\n",
        "2. **Сегменты MCC** — какие категории тянут оборот (см. график 04).\n",
        "3. **Сезонность / бакеты** — `datetime_id` (см. график 05).\n",
        "4. **Приоритет размещения** — ячейки с высоким оборотом и наличием target, но низким покрытием ВТБ (нужны внешние POI).\n",
        "5. **Модель** — бинарный target «есть целевой клиент в ячейке» + признаки из data (как в `atm_placement_model.ipynb`).\n",
        "\n## Графики\n",
    ]
    for fn in fig_paths:
        lines.append(f"\n![{fn}](../figures/{fn})\n")

    REPORT.write_text("".join(lines), encoding="utf-8")

    print("\n=== ИТОГО ===")
    print(f"Медиана суммы операции (sum): {med_tx:,.2f} руб.")
    print(f"Средняя сумма операции (sum): {mean_tx:,.2f} руб.")
    print(f"Медиана оборота H3-ячейки: {med_cell_turnover:,.2f} руб.")
    print(f"Средний оборот H3-ячейки: {mean_cell_turnover:,.2f} руб.")
    print(f"Медиана оборота ячейки с target: {med_turnover_target_h3:,.2f} руб.")
    print(f"Отчёт: {REPORT}")
    print(f"Картинки: {OUT_DIR}/")


if __name__ == "__main__":
    main()
