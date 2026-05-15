#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Генерация HTML: обзор data/target.parquet и карта по data2.xlsx (центры H3)."""

from __future__ import annotations

import html as html_module
import subprocess
import sys
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[1]
DATA_PQ = BASE / "Датасеты" / "Данные для продвинутого анализа" / "data.parquet"
TARGET_PQ = BASE / "Датасеты" / "Данные для продвинутого анализа" / "target.parquet"
DATA2_XLSX = BASE / "data2.xlsx"
OUT_DIR = BASE / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_OVERVIEW = OUT_DIR / "parquet_data_target_overview.html"
OUT_MAP = OUT_DIR / "data2_h3_locations_map.html"


def ensure_h3():
    try:
        import h3  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "h3", "-q"])
    import h3

    return __import__("h3")


def ensure_folium():
    try:
        import folium  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "folium", "-q"])
    return __import__("folium")


def pq_meta(path: Path) -> tuple[int, list[tuple[str, str]]]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    n = pf.metadata.num_rows
    sch = pf.schema_arrow
    cols = [(sch[i].name, str(sch[i].type)) for i in range(len(sch.names))]
    return n, cols


def pq_sample(path: Path, n_rows: int = 5000) -> pd.DataFrame:
    import pyarrow.parquet as pq

    t = pq.read_table(path)
    n = min(n_rows, t.num_rows)
    return t.slice(0, n).to_pandas()


def df_section(title: str, path: Path, sample: pd.DataFrame, total_rows: int, schema_rows: list[tuple[str, str]]) -> str:
    dtypes = sample.dtypes.astype(str).to_dict()
    desc = sample.describe(include="all").transpose()
    desc_html = desc.to_html(classes="tbl", border=0, float_format=lambda x: f"{x:.6g}" if isinstance(x, float) else str(x))
    head_html = sample.head(25).to_html(classes="tbl", border=0, index=True, na_rep="")
    schema_html = "<table class='tbl'><thead><tr><th>Колонка</th><th>Тип (Parquet)</th></tr></thead><tbody>"
    for c, t in schema_rows:
        schema_html += f"<tr><td>{html_module.escape(c)}</td><td>{html_module.escape(t)}</td></tr>"
    schema_html += "</tbody></table>"

    dtype_tbl = "<table class='tbl'><thead><tr><th>Колонка</th><th>dtype (sample)</th></tr></thead><tbody>"
    for k, v in dtypes.items():
        dtype_tbl += f"<tr><td>{html_module.escape(str(k))}</td><td>{html_module.escape(str(v))}</td></tr>"
    dtype_html = dtype_tbl + "</tbody></table>"

    return f"""
    <section class="block">
      <h2 id="{html_module.escape(path.name)}">{html_module.escape(title)}</h2>
      <p class="path"><code>{html_module.escape(str(path))}</code></p>
      <p><strong>Всего строк (Parquet metadata):</strong> {total_rows:,}</p>
      <p><strong>Ниже — первые до {len(sample):,} строк</strong> (для обзора в браузере; полный датасет в файле).</p>
      <h3>Схема Parquet</h3>
      {schema_html}
      <h3>Типы по выборке pandas</h3>
      {dtype_html}
      <h3>Пример данных (head)</h3>
      {head_html}
      <h3>Описательная статистика по выборке</h3>
      {desc_html}
    </section>
    """


def build_overview_html() -> None:
    n_data, sch_data = pq_meta(DATA_PQ)
    n_tgt, sch_tgt = pq_meta(TARGET_PQ)
    sample_data = pq_sample(DATA_PQ, 5000)
    sample_tgt = pq_sample(TARGET_PQ, 5000)

    body = f"""
<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Обзор data.parquet и target.parquet</title>
  <style>
    body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 24px; color: #1a1a1a; line-height: 1.45; }}
    h1 {{ font-size: 1.35rem; }}
    h2 {{ font-size: 1.1rem; margin-top: 2rem; border-bottom: 1px solid #ccc; padding-bottom: 0.25rem; }}
    h3 {{ font-size: 0.95rem; margin-top: 1.25rem; color: #444; }}
    .path {{ font-size: 0.85rem; color: #555; }}
    .note {{ background: #f4f8ff; border-left: 4px solid #2b6cb0; padding: 12px 16px; margin: 16px 0; }}
    table.tbl {{ border-collapse: collapse; width: 100%; font-size: 0.8rem; margin: 8px 0 24px; overflow-x: auto; display: block; max-height: 420px; }}
    table.tbl thead {{ position: sticky; top: 0; background: #eee; }}
    table.tbl th, table.tbl td {{ border: 1px solid #ddd; padding: 6px 8px; text-align: left; white-space: nowrap; }}
    .block {{ margin-bottom: 3rem; }}
    nav ul {{ padding-left: 1.2rem; }}
  </style>
</head>
<body>
  <h1>Обзор данных: <code>data.parquet</code> и <code>target.parquet</code></h1>
  <div class="note">
    <strong>С чем работаем.</strong> Оба файла — табличные выгрузки хакатона.
    <ul>
      <li><strong>data.parquet</strong> — транзакции/операции в разрезе H3 и клиента: суммы, количества, MCC и т.д.</li>
      <li><strong>target.parquet</strong> — пары <code>h3_index</code> + <code>customer_id</code> для целевой аудитории (кто «таргет» по заданию).</li>
    </ul>
    В HTML показаны схема, типы, первые строки и статистика по <em>выборке</em> из начала файла (не по всем миллионам строк — иначе страница была бы огромной).
  </div>
  <nav><strong>Перейти:</strong><ul>
    <li><a href="#data.parquet">data.parquet</a></li>
    <li><a href="#target.parquet">target.parquet</a></li>
  </ul></nav>
  {df_section("data.parquet", DATA_PQ, sample_data, n_data, sch_data)}
  {df_section("target.parquet", TARGET_PQ, sample_tgt, n_tgt, sch_tgt)}
  <p style="margin-top:3rem;font-size:0.85rem;color:#666;">Сгенерировано скриптом scripts/build_data_html_reports.py</p>
</body>
</html>
"""
    OUT_OVERVIEW.write_text(body, encoding="utf-8")
    print("Written:", OUT_OVERVIEW)


def build_data2_map_html() -> None:
    h3 = ensure_h3()
    folium = ensure_folium()

    data_df = pd.read_excel(DATA2_XLSX, sheet_name="data")
    tgt_df = pd.read_excel(DATA2_XLSX, sheet_name="target")

    uniq_h3 = data_df["h3_index"].dropna().astype(str).unique().tolist()
    rows = []
    for hx in uniq_h3:
        try:
            lat, lon = h3.cell_to_latlng(hx)
            rows.append({"h3_index": hx, "lat": lat, "lon": lon})
        except Exception:
            continue
    pts = pd.DataFrame(rows)
    if pts.empty:
        raise RuntimeError("Не удалось получить координаты из h3_index")

    c_lat, c_lon = float(pts["lat"].mean()), float(pts["lon"].mean())
    m = folium.Map(location=[c_lat, c_lon], zoom_start=10, tiles="cartodbpositron", control_scale=True)
    fg = folium.FeatureGroup(name="Центры H3 (data2 / лист data)", show=True)
    for _, r in pts.iterrows():
        folium.CircleMarker(
            location=[float(r["lat"]), float(r["lon"])],
            radius=4,
            color="#1f5380",
            weight=1,
            fill=True,
            fill_color="#3182ce",
            fill_opacity=0.65,
            popup=folium.Popup(
                f"<b>h3_index</b><br/>{html_module.escape(str(r['h3_index']))}",
                max_width=260,
            ),
        ).add_to(fg)
    fg.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    south, north = pts["lat"].min(), pts["lat"].max()
    west, east = pts["lon"].min(), pts["lon"].max()
    pad = 0.04
    m.fit_bounds([[south - pad, west - pad], [north + pad, east + pad]])

    m.save(str(OUT_MAP))

    # companion small overview for data2
    stats_html = f"""
    <h2>Лист <code>data</code></h2>
    <p>Строк: {len(data_df):,}; уникальных <code>h3_index</code>: {data_df['h3_index'].nunique():,}</p>
    <p>Колонки: {', '.join(html_module.escape(c) for c in data_df.columns)}</p>
    {data_df.head(15).to_html(classes='tbl', border=0, index=False, na_rep='')}
    <h2>Лист <code>target</code></h2>
    <p>Строк: {len(tgt_df):,}</p>
    <p>Колонки: {', '.join(html_module.escape(c) for c in tgt_df.columns)}</p>
    {tgt_df.head(15).to_html(classes='tbl', border=0, index=False, na_rep='')}
    """

    intro = f"""
<!DOCTYPE html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <title>Карта локаций по data2.xlsx (H3)</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 24px; max-width: 960px; }}
    .warn {{ background: #fff8e6; border-left: 4px solid #dd6b20; padding: 12px 16px; margin: 16px 0; }}
    table.tbl {{ border-collapse: collapse; width: 100%; font-size: 0.82rem; margin-top: 8px; }}
    table.tbl th, table.tbl td {{ border: 1px solid #ddd; padding: 6px 8px; }}
    code {{ background: #f0f0f0; padding: 2px 5px; }}
  </style>
</head>
<body>
  <h1>data2.xlsx — что внутри и где на карте</h1>
  <div class="warn">
    В <code>data2.xlsx</code> <strong>нет колонок широты/долготы банкоматов</strong> — только <code>h3_index</code> и транзакционные поля
    (как в <code>data.parquet</code>). Поэтому на интерактивной карте показаны <strong>географические центры уникальных H3-ячеек</strong>
    из листа <code>data</code> — это зоны активности, а не координаты конкретных банкоматов. Если появится файл с lat/lon банкоматов, его можно отрисовать отдельным слоём.
  </div>
  <p><strong>Интерактивная карта (отдельный файл):</strong> <a href="{OUT_MAP.name}">{OUT_MAP.name}</a></p>
  {stats_html}
  <p style="margin-top:2rem;font-size:0.85rem;color:#666;">Сгенерировано scripts/build_data_html_reports.py</p>
</body>
</html>
"""
    (OUT_DIR / "data2_xlsx_overview.html").write_text(intro, encoding="utf-8")

    print("Written:", OUT_MAP)
    print("Written:", OUT_DIR / "data2_xlsx_overview.html")


def main():
    build_overview_html()
    build_data2_map_html()


if __name__ == "__main__":
    main()
