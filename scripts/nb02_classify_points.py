# -*- coding: utf-8 -*-
"""§11 nb02: классификация OSM-точек (ВТБ / конкуренты). Отдельный файл — ячейка ноутбука подгружает его с диска через exec."""

import numpy as np
import pandas as pd

TEXT_COLS = ["name", "brand", "operator", "network", "official_name"]


def row_text(row):
    parts = []
    for c in TEXT_COLS:
        if c in row.index and pd.notna(row[c]):
            parts.append(str(row[c]))
    return " ".join(parts).lower()


def classify_points(gdf_pts, src_osm):
    if len(gdf_pts) == 0:
        empty = gdf_pts.copy()
        return empty, empty, empty, empty, empty, empty
    g = gdf_pts.reset_index(drop=True)
    meta = src_osm.reset_index(drop=True) if len(src_osm) == len(g) else None
    # Только DataFrame с текстовыми полями — без concat с GeoDataFrame OSM (дубликат geometry).
    if meta is not None:
        meta_txt = pd.DataFrame(index=g.index)
        for c in TEXT_COLS:
            meta_txt[c] = meta[c].values if c in meta.columns else np.nan
    else:
        meta_txt = pd.DataFrame({c: np.nan for c in TEXT_COLS}, index=g.index)
    texts = meta_txt.apply(row_text, axis=1)
    is_vtb = texts.str.contains("втб|vtb|vneshtorgbank", regex=True, na=False)
    comp_pat = (
        "сбер|sber|sberbank|альфа|alfa|тинькофф|tinkoff|t-bank|т-банк|газпромбанк|gazprom|"
        "райффайзен|raiffeisen|мкб|mkb|открытие|otkritie|псб|psb|совком|sovcom|россельхоз|rosselkhoz|"
        "почта банк|pochtabank|росбанк|rosbank|юникредит|unicredit"
    )
    is_comp = texts.str.contains(comp_pat, regex=True, na=False)
    vtb_atm = g.loc[is_vtb & ~is_comp].copy()
    comp_atm = g.loc[is_comp & ~is_vtb].copy()
    unk_atm = g.loc[~(is_vtb | is_comp)].copy()
    vtb_br = g.loc[is_vtb & ~is_comp].copy()
    comp_br = g.loc[is_comp & ~is_vtb].copy()
    unk_br = g.loc[~(is_vtb | is_comp)].copy()
    return vtb_atm, comp_atm, unk_atm, vtb_br, comp_br, unk_br
