#!/usr/bin/env python3
"""Генерирует 02_external... (полный), 02a_data_h3_checkpoint.ipynb и 02b_osm_scoring_from_checkpoint.ipynb."""
from __future__ import annotations

import json
from pathlib import Path


def L(s: str) -> list[str]:
    if not s.endswith("\n"):
        s += "\n"
    return [s]


def md(s: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": L(s)}


def code(s: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": L(s)}


ROOT = Path(__file__).resolve().parents[1]
NB_PATH = ROOT / "02_external_geo_features_and_layers_map.ipynb"
NB_PATH_A = ROOT / "02a_data_h3_checkpoint.ipynb"
NB_PATH_B = ROOT / "02b_osm_scoring_from_checkpoint.ipynb"


def pieces_to_cells(pieces: list[tuple[str, str]]) -> list[dict]:
    out: list[dict] = []
    for piece in pieces:
        if piece[0] == "md":
            out.append(md(piece[1]))
        else:
            out.append(code(piece[1]))
    return out


def write_nb(path: Path, cells: list[dict]) -> None:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
        },
        "cells": cells,
    }
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Wrote", path)


def main():
    prefix: list[dict] = []

    prefix.append(md("# 0. Дерево файлов проекта"))
    prefix.append(
        code(
            r"""from pathlib import Path

def print_tree(path=".", max_depth=4):
    path = Path(path)
    for p in sorted(path.rglob("*")):
        depth = len(p.relative_to(path).parts)
        if depth <= max_depth:
            indent = "  " * (depth - 1)
            print(f"{indent}- {p.name}")

print_tree(".", max_depth=4)
"""
        )
    )

    prefix.append(md("# 1. Импорты и установка зависимостей"))
    prefix.append(
        code(
            r"""import io
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

print(
    "Подсказка:\n"
    "pip install pandas numpy pyarrow openpyxl geopandas shapely h3 folium branca "
    "osmnx scikit-learn geopy requests matplotlib"
)


def pip_install(pkgs):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs.split()])


for pkg in (
    "pyarrow openpyxl geopandas shapely h3 folium branca osmnx scikit-learn geopy requests matplotlib"
).split():
    mod = "sklearn" if pkg == "scikit-learn" else pkg
    try:
        __import__(mod)
    except ImportError:
        pip_install(pkg)

import geopandas as gpd
import matplotlib.pyplot as plt
import requests
from shapely.geometry import Point, Polygon
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import BallTree

import branca.colormap as cm
import folium
import h3

try:
    import osmnx as ox
except Exception:
    ox = None

try:
    from geopy.distance import geodesic
except Exception:
    geodesic = None

try:
    from folium.plugins import Fullscreen, MeasureControl, MiniMap, MarkerCluster
except Exception:
    MiniMap = Fullscreen = MeasureControl = MarkerCluster = None

from IPython.display import display
"""
        )
    )

    # --- load rest from external chunk file to keep this generator readable ---
    chunk_path = Path(__file__).resolve().parent / "_nb02_pipeline.py"
    ns: dict = {}
    exec(chunk_path.read_text(encoding="utf-8"), ns, ns)

    write_nb(NB_PATH, prefix + pieces_to_cells(ns["NOTEBOOK_CELL_PIECES"]))
    write_nb(NB_PATH_A, prefix + pieces_to_cells(ns["NOTEBOOK_PART1"]))
    write_nb(NB_PATH_B, pieces_to_cells(ns["NOTEBOOK_PART2"]))


if __name__ == "__main__":
    main()
