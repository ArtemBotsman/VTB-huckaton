#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Карта Priority: векторные слои H3 (полигоны), классы «размещать / нейтрально / неприбыльно / избегать»
и линии от слабых ячеек к ближайшей сильной (иллюстрация перераспределения внимания).

При отсутствии POI/транспортных полей используются прокси (см. подпись на карте).
"""

from __future__ import annotations

import html as html_module
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
DATA_PQ = BASE / "Датасеты" / "Данные для продвинутого анализа" / "data.parquet"
TARGET_PQ = BASE / "Датасеты" / "Данные для продвинутого анализа" / "target.parquet"
POI_PATHS = [
    BASE / "Датасеты" / "poi_layers.parquet",
    BASE / "Датасеты" / "poi_layers.csv",
]
OUT_DIR = BASE / "outputs"
OUT_HTML = OUT_DIR / "priority_placement_map.html"


def ensure_h3():
    try:
        import h3  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "h3", "-q"])
    return __import__("h3")


def ensure_folium():
    try:
        import folium  # noqa: F401
        import branca.colormap as cm  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "folium", "branca", "-q"])
    import branca.colormap as cm
    import folium

    return folium, cm


def minmax_norm(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    if s.notna().sum() == 0:
        return pd.Series(0.0, index=s.index)
    lo, hi = float(s.min()), float(s.max())
    if hi <= lo:
        return pd.Series(0.0, index=s.index)
    return (s - lo) / (hi - lo)


def load_poi_all() -> pd.DataFrame:
    parts = []
    for p in POI_PATHS:
        if not p.exists():
            continue
        if p.suffix.lower() == ".csv":
            parts.append(pd.read_csv(p))
        else:
            parts.append(pd.read_parquet(p))
    if not parts:
        return pd.DataFrame(columns=["lat", "lon", "kind"])
    allp = pd.concat(parts, ignore_index=True)
    if "kind" not in allp.columns:
        return pd.DataFrame(columns=["lat", "lon", "kind"])
    return allp.dropna(subset=["lat", "lon"])


def nearest_km(source: pd.DataFrame, target: pd.DataFrame) -> np.ndarray:
    if target is None or len(target) == 0:
        return np.full(len(source), np.nan)
    from sklearn.neighbors import BallTree

    R = 6371.0088
    src = np.radians(source[["center_lat", "center_lon"]].astype(float).values)
    tgt = np.radians(target[["lat", "lon"]].astype(float).values)
    tree = BallTree(tgt, metric="haversine")
    d, _ = tree.query(src, k=1)
    return (d[:, 0] * R).astype(float)


def transit_score_from_tables(dist_m: np.ndarray, routes: np.ndarray) -> np.ndarray:
    """Баллы 0..1 по методичке, затем деление на 14 уже внутри raw_Transit."""
    d = np.asarray(dist_m, dtype=float)
    r = np.asarray(routes, dtype=float)
    score_near = np.zeros_like(d, dtype=float)
    score_near[np.isnan(d)] = 0.0
    ok = ~np.isnan(d)
    score_near[ok & (d <= 0.1)] = 8.0
    score_near[ok & (d > 0.1) & (d <= 0.2)] = 6.0
    score_near[ok & (d > 0.2) & (d <= 0.5)] = 2.0
    score_r = np.zeros_like(r, dtype=float)
    score_r[r <= 7] = 0.0
    score_r[(r > 7) & (r <= 15)] = 1.0
    score_r[(r > 15) & (r <= 25)] = 2.0
    score_r[(r > 25) & (r <= 37)] = 3.0
    score_r[(r > 37) & (r <= 50)] = 4.0
    score_r[(r > 50) & (r <= 70)] = 5.0
    score_r[r > 70] = 6.0
    raw = (score_near + score_r) / 14.0
    return np.clip(raw, 0.0, 1.0)


def build_cells() -> tuple[pd.DataFrame, str]:
    h3 = ensure_h3()
    tx = pd.read_parquet(DATA_PQ)
    tg = pd.read_parquet(TARGET_PQ)
    agg = tx.groupby("h3_index", as_index=False).agg(
        tx_count_total=("count", "sum"),
        tx_sum_total=("sum", "sum"),
        unique_customers=("customer_id", pd.Series.nunique),
    )
    tgt = tg.groupby("h3_index", as_index=False).agg(target_customers=("customer_id", pd.Series.nunique))
    df = agg.merge(tgt, on="h3_index", how="left")
    df["target_customers"] = df["target_customers"].fillna(0).astype(int)
    centers = df["h3_index"].map(lambda x: h3.cell_to_latlng(x))
    df["center_lat"] = [c[0] for c in centers]
    df["center_lon"] = [c[1] for c in centers]

    poi = load_poi_all()

    def layer(kind: str) -> pd.DataFrame:
        if poi.empty:
            return pd.DataFrame(columns=["lat", "lon"])
        return poi.loc[poi["kind"].astype(str) == kind, ["lat", "lon"]].dropna().reset_index(drop=True)

    metro = layer("metro")
    mall = layer("mall")
    office = layer("office")
    university = layer("university")
    pharmacy = layer("pharmacy")
    comp = layer("competitor_atm")

    w_metro, w_mall, w_off, w_uni, w_ph = 1.2, 1.0, 1.0, 0.9, 0.5
    df["metro_count"] = 0
    df["mall_count"] = 0
    df["office_count"] = 0
    df["university_count"] = 0
    df["pharmacy_count"] = 0
    df["competitor_atm_count"] = 0

    notes = []
    if not poi.empty:
        res = h3.get_resolution(str(df["h3_index"].iloc[0]))
        count_maps: dict[str, dict[str, int]] = {}

        def bump(kind: str, hx: str):
            count_maps.setdefault(kind, {})
            count_maps[kind][hx] = count_maps[kind].get(hx, 0) + 1

        for kind, pts in [
            ("metro", metro),
            ("mall", mall),
            ("office", office),
            ("university", university),
            ("pharmacy", pharmacy),
            ("competitor_atm", comp),
        ]:
            if len(pts) == 0:
                continue
            for _, pr in pts.iterrows():
                try:
                    hx = h3.latlng_to_cell(float(pr["lat"]), float(pr["lon"]), res)
                except Exception:
                    continue
                bump(kind, hx)

        df["metro_count"] = df["h3_index"].map(count_maps.get("metro", {})).fillna(0).astype(int)
        df["mall_count"] = df["h3_index"].map(count_maps.get("mall", {})).fillna(0).astype(int)
        df["office_count"] = df["h3_index"].map(count_maps.get("office", {})).fillna(0).astype(int)
        df["university_count"] = df["h3_index"].map(count_maps.get("university", {})).fillna(0).astype(int)
        df["pharmacy_count"] = df["h3_index"].map(count_maps.get("pharmacy", {})).fillna(0).astype(int)
        df["competitor_atm_count"] = df["h3_index"].map(count_maps.get("competitor_atm", {})).fillna(0).astype(int)
    else:
        notes.append("POI-слой не найден — POI_score и расстояние до метро считаются прокси.")

    raw_poi = (
        w_metro * df["metro_count"]
        + w_mall * df["mall_count"]
        + w_off * df["office_count"]
        + w_uni * df["university_count"]
        + w_ph * df["pharmacy_count"]
    )
    if raw_poi.sum() == 0:
        raw_poi = np.log1p(df["tx_count_total"].astype(float))
        notes.append("POI_score: прокси = нормализованный log(1 + число транзакций).")
    df["POI_score"] = minmax_norm(pd.Series(raw_poi, index=df.index))

    dist_km_metro = nearest_km(df, metro) if len(metro) else np.full(len(df), np.nan)
    df["dist_km_metro"] = dist_km_metro
    routes = np.zeros(len(df))
    if "routes_count" in df.columns:
        routes = df["routes_count"].astype(float).values

    if np.isfinite(dist_km_metro).sum() > 10:
        raw_tr = transit_score_from_tables(dist_km_metro, routes)
        df["Transit_score"] = minmax_norm(pd.Series(raw_tr, index=df.index))
        notes.append("Transit_score: по расстоянию до ближайшего метро (км) и маршрутам (0, если нет данных).")
    else:
        df["Transit_score"] = minmax_norm(np.log1p(df["tx_count_total"].astype(float)))
        notes.append("Transit_score: прокси = нормализованный log(1 + транзакции).")

    log_c = np.log1p(df["tx_count_total"].astype(float))
    log_s = np.log1p(df["tx_sum_total"].astype(float))
    txn = 0.6 * minmax_norm(log_c) + 0.4 * minmax_norm(log_s)
    df["TXN_norm"] = txn

    comp_raw = df["competitor_atm_count"].astype(float)
    if comp_raw.sum() == 0:
        comp_raw = pd.Series(0.0, index=df.index)
        notes.append("Competitor_density: нет конкурентов в данных — везде 0.")
    df["Competitor_density"] = minmax_norm(comp_raw)

    df["Priority"] = (
        0.30 * df["POI_score"]
        + 0.30 * df["Transit_score"]
        + 0.25 * df["TXN_norm"]
        + 0.15 * (1.0 - df["Competitor_density"])
    )

    q = df["Priority"].quantile([0.05, 0.25, 0.75])
    lo, mid, hi = float(q[0.05]), float(q[0.25]), float(q[0.75])

    def cls(v: float) -> str:
        if v >= hi:
            return "profit"
        if v >= mid:
            return "neutral"
        if v >= lo:
            return "weak"
        return "avoid"

    df["placement_class"] = df["Priority"].map(cls)
    note_html = "<br/>".join(html_module.escape(x) for x in notes)
    return df, note_html


def to_geojson(df: pd.DataFrame, h3) -> dict:
    feats = []
    for _, row in df.iterrows():
        hx = row["h3_index"]
        boundary = h3.cell_to_boundary(hx)
        ring = [[float(lo), float(la)] for la, lo in boundary]
        if ring[0] != ring[-1]:
            ring.append(ring[0])
        props = {
            "h3_index": str(hx),
            "Priority": float(row["Priority"]),
            "POI_score": float(row["POI_score"]),
            "Transit_score": float(row["Transit_score"]),
            "TXN_norm": float(row["TXN_norm"]),
            "Competitor_density": float(row["Competitor_density"]),
            "placement_class": row["placement_class"],
        }
        feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]}, "properties": props})
    return {"type": "FeatureCollection", "features": feats}


def add_flow_lines(m, df: pd.DataFrame, h3, folium, max_lines: int = 120):
    strong = df[df["placement_class"] == "profit"].copy()
    weak = df[df["placement_class"] == "avoid"].copy()
    if len(strong) == 0 or len(weak) == 0:
        return
    s_lat = strong["center_lat"].values
    s_lon = strong["center_lon"].values
    w_lat = weak["center_lat"].values
    w_lon = weak["center_lon"].values
    rng = np.random.default_rng(42)
    idx = rng.choice(len(weak), size=min(max_lines, len(weak)), replace=False)
    fg = folium.FeatureGroup(name="Векторы: из «избегать» к ближайшей «прибыльной»", show=False)
    for i in idx:
        la0, lo0 = float(w_lat[i]), float(w_lon[i])
        dmin = 1e18
        jb = 0
        for j in range(len(strong)):
            la1, lo1 = float(s_lat[j]), float(s_lon[j])
            # haversine km
            ph1, th1, ph2, th2 = map(math.radians, (la0, lo0, la1, lo1))
            d = 2 * 6371 * math.asin(
                math.sqrt(
                    math.sin((ph2 - ph1) / 2) ** 2
                    + math.cos(ph1) * math.cos(ph2) * math.sin((th2 - th1) / 2) ** 2
                )
            )
            if d < dmin:
                dmin, jb = d, j
        la1, lo1 = float(s_lat[jb]), float(s_lon[jb])
        folium.PolyLine(
            locations=[(la0, lo0), (la1, lo1)],
            color="#d35400",
            weight=2,
            opacity=0.45,
            dash_array="6 4",
        ).add_to(fg)
    fg.add_to(m)


def main():
    h3 = ensure_h3()
    folium, cm = ensure_folium()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df, note_html = build_cells()
    gj = to_geojson(df, h3)

    lat0, lon0 = float(df["center_lat"].mean()), float(df["center_lon"].mean())
    m = folium.Map(location=[lat0, lon0], zoom_start=10, tiles="cartodbpositron", control_scale=True)

    cmap = cm.LinearColormap(
        colors=["#ffffcc", "#fed976", "#feb24c", "#fd8d3c", "#f03b20", "#800026"],
        vmin=float(df["Priority"].min()),
        vmax=float(df["Priority"].max()),
        caption="Priority",
    )

    def style_priority(feature):
        v = float(feature["properties"]["Priority"])
        return {
            "fillColor": cmap(v),
            "color": "#333",
            "weight": 1,
            "fillOpacity": 0.55,
        }

    fg_pri = folium.FeatureGroup(name="Priority (заливка H3)", show=True)
    folium.GeoJson(
        gj,
        style_function=style_priority,
        tooltip=folium.GeoJsonTooltip(
            fields=["h3_index", "Priority", "POI_score", "Transit_score", "TXN_norm", "Competitor_density", "placement_class"],
            aliases=[
                "h3",
                "Priority",
                "POI",
                "Transit",
                "TXN",
                "Конкуренты",
                "класс",
            ],
            sticky=True,
        ),
    ).add_to(fg_pri)
    fg_pri.add_to(m)

    colors_cls = {
        "profit": "#27ae60",
        "neutral": "#f39c12",
        "weak": "#e67e22",
        "avoid": "#c0392b",
    }

    def style_class(feature):
        c = feature["properties"]["placement_class"]
        col = colors_cls.get(c, "#888")
        return {
            "fillOpacity": 0.0,
            "color": col,
            "weight": 4,
            "opacity": 0.9,
        }

    fg_cls = folium.FeatureGroup(name="Класс размещения (только контур)", show=False)
    folium.GeoJson(
        gj,
        style_function=style_class,
        tooltip=folium.GeoJsonTooltip(fields=["h3_index", "placement_class", "Priority"], aliases=["h3", "класс", "Priority"]),
    ).add_to(fg_cls)
    fg_cls.add_to(m)

    add_flow_lines(m, df, h3, folium)

    legend_html = f"""
    <div style="position: fixed; bottom: 28px; left: 28px; width: 320px; z-index:9999; font-size:12px;
         background-color: white; padding: 10px 12px; border:2px solid grey; border-radius:4px;">
    <b>Классы (по квантилям Priority)</b><br/>
    <span style="color:#27ae60">■</span> <b>profit</b> — имеет смысл рассматривать размещение (верх ~25%)<br/>
    <span style="color:#f39c12">■</span> <b>neutral</b> — нейтрально<br/>
    <span style="color:#e67e22">■</span> <b>weak</b> — низкая привлекательность<br/>
    <span style="color:#c0392b">■</span> <b>avoid</b> — избегать новых точек / «убрать с радара» (нижние ~5%)<br/>
    <hr style="margin:6px 0"/>
    <b>Прокси / данные</b><br/>{note_html}
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))
    cmap.add_to(m)

    try:
        from folium.plugins import MiniMap, Fullscreen, MeasureControl

        MiniMap(tile_layer="CartoDB positron", zoom_level_offset=-4).add_to(m)
        Fullscreen().add_to(m)
        MeasureControl(primary_length_unit="kilometers").add_to(m)
    except Exception:
        pass

    folium.LayerControl(collapsed=False).add_to(m)
    south, north = df["center_lat"].min(), df["center_lat"].max()
    west, east = df["center_lon"].min(), df["center_lon"].max()
    pad = 0.04
    m.fit_bounds([[south - pad, west - pad], [north + pad, east + pad]])

    m.save(str(OUT_HTML))
    print("Карта сохранена: outputs/priority_placement_map.html")


if __name__ == "__main__":
    main()
